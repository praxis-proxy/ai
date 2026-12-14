-- SPDX-License-Identifier: Apache-2.0
-- Copyright (c) 2026 Praxis Contributors
-- Apply as the external schema owner on an empty database or drained v1 ledger.
-- Stop all previous writers before upgrading. Praxis never applies DDL.
-- Grant only the named routines to service and operator roles (see runbook).
BEGIN;
CREATE SCHEMA IF NOT EXISTS praxis_usage;
REVOKE ALL ON SCHEMA praxis_usage FROM PUBLIC;
SET LOCAL search_path = pg_catalog, praxis_usage, pg_temp;

CREATE TABLE IF NOT EXISTS praxis_usage.windows (
    tenant text PRIMARY KEY, seconds bigint NOT NULL CHECK (seconds > 0)
);
CREATE TABLE IF NOT EXISTS praxis_usage.balances (
    tenant text NOT NULL, project text NOT NULL, subject text NOT NULL,
    bucket bigint NOT NULL, ceiling bigint NOT NULL, used bigint NOT NULL,
    PRIMARY KEY (tenant, project, subject, bucket),
    CHECK (used BETWEEN 0 AND ceiling)
);
CREATE TABLE IF NOT EXISTS praxis_usage.operations (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    tenant text NOT NULL, project text NOT NULL, subject text NOT NULL,
    protocol text NOT NULL, operation_key uuid NOT NULL, resource text NOT NULL,
    bucket bigint NOT NULL, reserved bigint NOT NULL CHECK (reserved > 0),
    charged bigint NOT NULL CHECK (charged BETWEEN 0 AND reserved),
    pending bigint CHECK (pending BETWEEN 0 AND reserved),
    final boolean NOT NULL, revision bigint NOT NULL DEFAULT 0,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    UNIQUE (tenant, project, subject, protocol, operation_key)
);
CREATE INDEX IF NOT EXISTS outstanding ON praxis_usage.operations (tenant, project, created_at) WHERE NOT final;
CREATE TABLE IF NOT EXISTS praxis_usage.audit (
    operation_id bigint REFERENCES praxis_usage.operations, revision bigint NOT NULL,
    event text NOT NULL, actor text NOT NULL DEFAULT session_user, reason text NOT NULL,
    before_units bigint NOT NULL, after_units bigint NOT NULL,
    adjustment_id uuid UNIQUE, recorded_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (operation_id, revision)
);

-- Preserve v1 history and conservatively treat old reservations as possibly sent.
ALTER TABLE praxis_usage.operations ADD COLUMN IF NOT EXISTS dispatched boolean NOT NULL DEFAULT true;
ALTER TABLE praxis_usage.windows ADD COLUMN IF NOT EXISTS bucket bigint;
ALTER TABLE praxis_usage.windows ADD COLUMN IF NOT EXISTS ends_at bigint;
UPDATE praxis_usage.windows w SET bucket = last.bucket, ends_at = last.bucket + w.seconds
  FROM (SELECT tenant, max(bucket) AS bucket FROM praxis_usage.balances GROUP BY tenant) last
  WHERE last.tenant = w.tenant AND w.bucket IS NULL;

-- The first accepted admission after rollover selects the next duration.
-- Clamp the first bucket to the previous end when a longer window would
-- overlap old balances. Settlement continues to use the original bucket.
CREATE OR REPLACE FUNCTION praxis_usage.window_for(t text, duration bigint) RETURNS bigint
LANGUAGE plpgsql SET search_path = pg_catalog, praxis_usage, pg_temp AS $$
DECLARE w windows; epoch_now bigint; aligned bigint;
BEGIN
    INSERT INTO windows(tenant,seconds) VALUES(t,duration) ON CONFLICT DO NOTHING;
    SELECT * INTO STRICT w FROM windows WHERE tenant = t FOR UPDATE;
    epoch_now := floor(extract(epoch FROM clock_timestamp()))::bigint;
    IF w.ends_at IS NULL OR epoch_now >= w.ends_at THEN
        aligned := (epoch_now / duration) * duration;
        w.bucket := greatest(aligned, w.ends_at);
        UPDATE windows SET seconds = duration, bucket = w.bucket, ends_at = aligned + duration WHERE tenant = t;
    ELSIF w.seconds <> duration THEN
        RAISE EXCEPTION 'window policy conflict' USING ERRCODE = 'P4102';
    END IF;
    RETURN w.bucket;
END $$;

-- Serialize only writers in the same tenant. A rejected child rolls back
-- the operation key and all parent increments in the same SQL statement.
CREATE OR REPLACE FUNCTION praxis_usage.admit(t text, p text, s text, proto text, k uuid, resource_name text,
    amount bigint, fixed boolean, duration bigint, caps bigint[]) RETURNS bigint
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, praxis_usage, pg_temp AS $$
DECLARE start_at bigint; receipt bigint; level integer; actual_cap bigint;
BEGIN
    IF t = '' OR p = '' OR s = '' OR amount <= 0 OR duration NOT BETWEEN 1 AND 31536000 OR cardinality(caps) <> 3
       OR amount > caps[3] OR caps[3] > caps[2] OR caps[2] > caps[1] THEN
        RAISE EXCEPTION 'invalid admission';
    END IF;
    -- A replay from an older deployment cannot select the next duration.
    -- The unique constraint below also catches concurrent first attempts.
    IF EXISTS (SELECT FROM operations WHERE tenant=t AND project=p AND subject=s
               AND protocol=proto AND operation_key=k) THEN RETURN 0; END IF;
    start_at := window_for(t,duration);
    INSERT INTO operations (tenant, project, subject, protocol, operation_key, resource, bucket, reserved, charged, final, dispatched)
        VALUES (t,p,s,proto,k,resource_name,start_at,amount,amount,fixed,fixed)
        ON CONFLICT DO NOTHING RETURNING id INTO receipt;
    IF receipt IS NULL THEN RETURN 0; END IF;
    FOR level IN 1..3 LOOP
        INSERT INTO balances VALUES (t, CASE WHEN level > 1 THEN p ELSE '' END,
            CASE WHEN level = 3 THEN s ELSE '' END, start_at, caps[level], amount)
            ON CONFLICT (tenant, project, subject, bucket) DO UPDATE SET used = balances.used + amount
            WHERE balances.ceiling = excluded.ceiling AND balances.used + amount <= balances.ceiling;
        IF NOT FOUND THEN
            SELECT ceiling INTO STRICT actual_cap FROM balances
              WHERE tenant = t AND bucket = start_at AND project = CASE WHEN level > 1 THEN p ELSE '' END
                AND subject = CASE WHEN level = 3 THEN s ELSE '' END;
            IF actual_cap <> caps[level] THEN
                RAISE EXCEPTION 'budget policy conflict' USING ERRCODE = 'P4102';
            END IF;
            RAISE EXCEPTION 'exhausted' USING ERRCODE = 'P4101';
        END IF;
    END LOOP;
    INSERT INTO audit VALUES(receipt,0,CASE WHEN fixed THEN 'fixed' ELSE 'reserve' END,DEFAULT,proto,0,amount);
    RETURN receipt;
END $$;

-- Claim exactly one attempt. The first provider write is forbidden until
-- this statement commits. An abandoned unclaimed reservation is refundable.
CREATE OR REPLACE FUNCTION praxis_usage.begin_dispatch(t text, p text, receipt bigint) RETURNS boolean
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, praxis_usage, pg_temp AS $$
BEGIN
    UPDATE operations SET dispatched = true WHERE id = receipt AND tenant = t AND project = p
        AND protocol = 'responses' AND NOT final AND NOT dispatched AND pending IS NULL;
    RETURN FOUND;
END $$;

-- Commit the terminal observation before applying it. A lost acknowledgement
-- may be retried, but a different result cannot replace the first observation.
CREATE OR REPLACE FUNCTION praxis_usage.observe(t text, p text, receipt bigint, units bigint) RETURNS boolean
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, praxis_usage, pg_temp AS $$
DECLARE op operations;
BEGIN
    SELECT * INTO STRICT op FROM operations WHERE id = receipt AND tenant = t AND project = p
        AND protocol = 'responses' FOR UPDATE;
    IF units IS NULL OR (NOT op.dispatched AND units <> 0) THEN RETURN false; END IF;
    IF op.final THEN
        RETURN EXISTS(SELECT FROM audit WHERE operation_id = receipt AND revision = 1
                      AND event IN ('settle','unused') AND after_units = units);
    END IF;
    IF op.pending IS NOT NULL THEN RETURN op.pending = units; END IF;
    UPDATE operations SET pending = units WHERE id = receipt;
    RETURN true;
END $$;

-- Private helper. Callers hold the operation row lock. Never use the current
-- window or policy for refunds, including after a deployment or a reset.
CREATE OR REPLACE FUNCTION praxis_usage.finish(op praxis_usage.operations, units bigint, kind text, note text, change_id uuid)
RETURNS void LANGUAGE plpgsql SET search_path = pg_catalog, praxis_usage, pg_temp AS $$
DECLARE affected integer;
BEGIN
    UPDATE balances SET used = used + units - op.charged
        WHERE tenant = op.tenant AND bucket = op.bucket
        AND ((project = '' AND subject = '') OR (project = op.project AND subject IN ('',op.subject)));
    GET DIAGNOSTICS affected = ROW_COUNT;
    IF affected <> 3 THEN RAISE EXCEPTION 'missing balance'; END IF;
    UPDATE operations SET charged = units, final = true, pending = NULL, revision = op.revision + 1 WHERE id = op.id;
    INSERT INTO audit VALUES(op.id,op.revision + 1,kind,DEFAULT,note,op.charged,units,change_id);
END $$;

-- A specific receipt waits for the lock. Background workers skip busy rows.
-- Five minutes exceeds the maximum connect + turn deadline (120 seconds).
CREATE OR REPLACE FUNCTION praxis_usage.reconcile(t text, p text, receipt bigint DEFAULT NULL) RETURNS integer
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, praxis_usage, pg_temp AS $$
DECLARE op operations; processed integer := 0;
BEGIN
    IF receipt IS NOT NULL THEN
        SELECT * INTO STRICT op FROM operations WHERE id = receipt AND tenant = t AND project = p FOR UPDATE;
        IF op.final THEN RETURN 0; END IF;
        IF op.pending IS NULL THEN RAISE EXCEPTION 'no observation'; END IF;
        PERFORM finish(op, op.pending, 'settle', 'observed usage', NULL);
        RETURN 1;
    END IF;
    FOR op IN SELECT * FROM operations WHERE tenant = t AND project = p AND NOT final
        AND (pending IS NOT NULL OR created_at < clock_timestamp() - interval '5 minutes')
        ORDER BY created_at LIMIT 128 FOR UPDATE SKIP LOCKED
    LOOP
        IF op.pending IS NULL AND NOT op.dispatched THEN
            PERFORM finish(op, 0, 'unused', 'cancelled before provider dispatch', NULL);
        ELSIF op.pending IS NULL THEN
            PERFORM finish(op, op.reserved, 'expired', 'unknown usage, review required', NULL);
        ELSE
            PERFORM finish(op, op.pending, 'settle', 'observed usage', NULL);
        END IF;
        processed := processed + 1;
    END LOOP;
    RETURN processed;
END $$;

-- Grant to a distinct human operations role. Compare-and-set guards against
-- two reviewers applying different corrections to the same revision.
CREATE OR REPLACE FUNCTION praxis_usage.adjust(t text, p text, receipt bigint, expected bigint,
    units bigint, change_id uuid, note text) RETURNS bigint
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, praxis_usage, pg_temp AS $$
DECLARE op operations; prior audit;
BEGIN
    SELECT * INTO STRICT op FROM operations WHERE id = receipt AND tenant = t AND project = p FOR UPDATE;
    SELECT * INTO prior FROM audit WHERE adjustment_id = change_id;
    IF FOUND THEN
        IF prior.operation_id = receipt AND prior.revision = expected + 1 AND prior.after_units = units
            AND prior.reason = note AND prior.actor = session_user THEN RETURN prior.revision; END IF;
        RAISE EXCEPTION 'conflicting adjustment';
    END IF;
    IF NOT op.final OR expected IS DISTINCT FROM op.revision OR change_id IS NULL
        OR note IS NULL OR length(btrim(note)) NOT BETWEEN 1 AND 512 THEN
        RAISE EXCEPTION 'stale or invalid adjustment';
    END IF;
    PERFORM finish(op, units, 'adjust', note, change_id);
    RETURN op.revision + 1;
END $$;
-- Only unresolved expirations appear here. An audited correction moves
-- the operation to a new revision and removes it from the review queue.
CREATE OR REPLACE VIEW praxis_usage.review_required AS
    SELECT o.tenant, o.project, o.id, o.operation_key, o.revision, o.charged, a.recorded_at
    FROM praxis_usage.operations o JOIN praxis_usage.audit a
      ON a.operation_id = o.id AND a.revision = o.revision
    WHERE a.event = 'expired';
REVOKE ALL ON praxis_usage.review_required FROM PUBLIC;

-- Expose aggregate health without granting runtime users direct table access.
CREATE OR REPLACE FUNCTION praxis_usage.health(t text, p text) RETURNS TABLE(outstanding bigint, oldest bigint)
LANGUAGE sql SECURITY DEFINER SET search_path = pg_catalog, praxis_usage, pg_temp AS $$
    SELECT count(*), coalesce(extract(epoch FROM clock_timestamp() - min(created_at))::bigint,0)
    FROM operations WHERE tenant = t AND project = p AND NOT final
$$;
REVOKE ALL ON ALL FUNCTIONS IN SCHEMA praxis_usage FROM PUBLIC;
COMMIT;
