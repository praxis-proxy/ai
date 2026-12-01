// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Bounded transfer decoding for the scripted backend's request capture.

use bytes::Bytes;
use tokio::io::{AsyncBufRead, AsyncBufReadExt as _, AsyncReadExt as _};

use super::{MAX_HEAD_BYTES, MAX_REQUEST_BODY_BYTES};

/// Decode framing while preserving the exact payload, including non-UTF-8 bytes.
pub(super) async fn read(mut reader: impl AsyncBufRead + Unpin) -> Option<Bytes> {
    let mut body = Vec::new();
    loop {
        let mut budget = MAX_HEAD_BYTES;
        let line = read_line(&mut reader, &mut budget).await?;
        let digits = line.split(|byte| *byte == b';').next()?;
        if digits.is_empty() || !digits.iter().all(u8::is_ascii_hexdigit) {
            return None;
        }
        let size = usize::from_str_radix(std::str::from_utf8(digits).ok()?, 16).ok()?;
        if size == 0 {
            let mut budget = MAX_HEAD_BYTES;
            while !read_line(&mut reader, &mut budget).await?.is_empty() {}
            return Some(Bytes::from(body));
        }
        append_chunk(&mut reader, &mut body, size).await?;
    }
}

/// Enforce the decoded cap before allocating or consuming a chunk's payload.
async fn append_chunk(reader: &mut (impl AsyncBufRead + Unpin), body: &mut Vec<u8>, size: usize) -> Option<()> {
    let start = body.len();
    let end = start.checked_add(size)?;
    if end > MAX_REQUEST_BODY_BYTES {
        return None;
    }
    body.resize(end, 0);
    reader.read_exact(body.get_mut(start..)?).await.ok()?;
    let mut terminator = [0; 2];
    reader.read_exact(&mut terminator).await.ok()?;
    (terminator == *b"\r\n").then_some(())
}

/// Bound each size line and the aggregate trailer block before appending bytes.
async fn read_line(reader: &mut (impl AsyncBufRead + Unpin), budget: &mut usize) -> Option<Vec<u8>> {
    let mut line = Vec::new();
    let read = (&mut *reader)
        .take(u64::try_from(*budget).ok()?)
        .read_until(b'\n', &mut line)
        .await
        .ok()?;
    *budget = budget.checked_sub(read)?;
    let end = line.len().checked_sub(2)?;
    if line.get(end..)? != b"\r\n" {
        return None;
    }
    line.truncate(end);
    Some(line)
}

#[cfg(test)]
mod tests {
    use tokio::io::BufReader;

    use super::*;

    /// Invalid framing and oversized declarations cannot become captured requests.
    #[tokio::test]
    async fn rejects_invalid_or_oversized_chunks() {
        for wire in [
            "garbage\r\n",
            "+1\r\nx\r\n0\r\n\r\n",
            "1\r\nx!!0\r\n\r\n",
            "2\r\nx",
            "0\r\nmissing trailer terminator",
            "1000001\r\n",
            "ffffffffffffffffffffffffffffffff\r\n",
        ] {
            assert!(read(BufReader::new(wire.as_bytes())).await.is_none());
        }
        let oversized_line = "a".repeat(MAX_HEAD_BYTES + 1);
        assert!(read(BufReader::new(oversized_line.as_bytes())).await.is_none());
    }

    /// Binary payloads are decoded without converting the body to a string.
    #[tokio::test]
    async fn preserves_binary_payload_and_bounds_trailers() {
        assert_eq!(
            read(BufReader::new(&b"1\r\n\xff\r\n0\r\n\r\n"[..])).await,
            Some(Bytes::from_static(b"\xff"))
        );
        let wire = format!("0\r\n{}\r\n\r\n", "X: y\r\n".repeat(MAX_HEAD_BYTES / 6 + 1));
        assert!(read(BufReader::new(wire.as_bytes())).await.is_none());
    }

    /// The cap applies to the accumulated payload, with the exact limit accepted.
    #[tokio::test]
    async fn bounds_the_sum_of_decoded_chunks() {
        let mut body = vec![b'a'; MAX_REQUEST_BODY_BYTES - 1];
        let mut reader = BufReader::new(&b"b\r\nc\r\n"[..]);
        assert!(append_chunk(&mut reader, &mut body, 1).await.is_some());
        assert_eq!(body.len(), MAX_REQUEST_BODY_BYTES);
        assert_eq!(body.last(), Some(&b'b'));
        assert!(append_chunk(&mut reader, &mut body, 1).await.is_none());
        assert_eq!(body.len(), MAX_REQUEST_BODY_BYTES);
    }
}
