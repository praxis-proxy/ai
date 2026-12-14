-- SPDX-License-Identifier: Apache-2.0
-- Copyright (c) 2026 Praxis Contributors
-- Disposable test database only. Run after schema.sql as a test administrator.
-- Roll back both roles, grants, and accounting entries at the end.
BEGIN;
CREATE ROLE usage_runtime;
CREATE ROLE usage_reviewer;
GRANT USAGE ON SCHEMA praxis_usage TO usage_runtime, usage_reviewer;
GRANT EXECUTE ON FUNCTION
  praxis_usage.admit(text,text,text,text,uuid,text,bigint,boolean,bigint,bigint[]),
  praxis_usage.begin_dispatch(text,text,bigint),
  praxis_usage.health(text,text),
  praxis_usage.observe(text,text,bigint,bigint),
  praxis_usage.reconcile(text,text,bigint) TO usage_runtime;
GRANT SELECT ON praxis_usage.operations, praxis_usage.balances, praxis_usage.audit,
  praxis_usage.review_required TO usage_reviewer;
GRANT EXECUTE ON FUNCTION
  praxis_usage.adjust(text,text,bigint,bigint,bigint,uuid,text) TO usage_reviewer;

SET LOCAL SESSION AUTHORIZATION usage_runtime;
DO $$
DECLARE receipt bigint;
BEGIN
    receipt := praxis_usage.admit('grant-test','support','one','responses',
        gen_random_uuid(),'model',24,false,86400,ARRAY[200,100,50]::bigint[]);
    PERFORM set_config('test.receipt',receipt::text,true);
    IF NOT praxis_usage.begin_dispatch('grant-test','support',receipt) THEN
        RAISE EXCEPTION 'dispatch was not claimed';
    END IF;
    PERFORM * FROM praxis_usage.health('grant-test','support');
    IF NOT praxis_usage.observe('grant-test','support',receipt,12)
        OR praxis_usage.reconcile('grant-test','support',receipt) <> 1 THEN
        RAISE EXCEPTION 'runtime settlement failed';
    END IF;
    IF has_function_privilege('praxis_usage.adjust(text,text,bigint,bigint,bigint,uuid,text)','EXECUTE')
       OR has_table_privilege('praxis_usage.review_required','SELECT')
       OR has_table_privilege('praxis_usage.audit','UPDATE')
       OR has_table_privilege('praxis_usage.balances','UPDATE') THEN
        RAISE EXCEPTION 'excessive runtime privileges';
    END IF;
END $$;
RESET SESSION AUTHORIZATION;
SET LOCAL SESSION AUTHORIZATION usage_reviewer;
DO $$
DECLARE receipt bigint := current_setting('test.receipt')::bigint;
BEGIN
    IF praxis_usage.adjust('grant-test','support',receipt,1,11,gen_random_uuid(),'review-123') <> 2 THEN
        RAISE EXCEPTION 'adjustment failed';
    END IF;
    IF NOT EXISTS (SELECT FROM praxis_usage.audit WHERE operation_id=receipt AND revision=2
                   AND actor='usage_reviewer' AND before_units=12 AND after_units=11)
       OR has_table_privilege('praxis_usage.operations','UPDATE')
       OR NOT has_table_privilege('praxis_usage.review_required','SELECT')
       OR has_table_privilege('praxis_usage.audit','DELETE') THEN
        RAISE EXCEPTION 'reviewer attribution or privilege check failed';
    END IF;
END $$;
ROLLBACK;
