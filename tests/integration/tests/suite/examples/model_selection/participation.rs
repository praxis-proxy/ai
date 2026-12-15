// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Non-chat uploads must bypass selection buffering in both administrative modes.

use std::{
    io::{BufRead as _, BufReader, Read as _, Write as _},
    net::TcpStream,
    sync::mpsc,
    time::Duration,
};

use praxis_test_utils::parse_status;

#[test]
fn model_selection_non_chat_upload_reaches_upstream_before_eof() -> Result<(), Box<dyn std::error::Error + Send + Sync>>
{
    for mode in ["respect_client", "auto_route"] {
        for (method, path) in [
            ("POST", "/mcp"),
            ("POST", "/v1/responses"),
            ("PUT", "/v1/chat/completions"),
        ] {
            split_upload(mode, method, path)?;
        }
    }
    Ok(())
}

/// Gate the request tail on actual upstream receipt of the prefix.
fn split_upload(mode: &str, method: &str, path: &str) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let expected = b"abcdef";
    let proxy_port = praxis_test_utils::free_port();
    let (tx, rx) = mpsc::channel();
    let (complete_tx, complete_rx) = mpsc::channel();
    let backend = praxis_test_utils::net::backend::spawn_tcp_server_with_shutdown(move |mut socket| {
        let result = (|| -> std::io::Result<Vec<u8>> {
            socket.set_read_timeout(Some(Duration::from_secs(5)))?;
            let mut reader = BufReader::new(&mut socket);
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line)? == 0 {
                    return Err(std::io::ErrorKind::UnexpectedEof.into());
                }
                if line == "\r\n" {
                    break;
                }
            }
            let mut prefix = [0; 3];
            reader.read_exact(&mut prefix)?;
            tx.send(prefix).map_err(std::io::Error::other)?;
            let mut tail = [0; 3];
            reader.read_exact(&mut tail)?;
            socket.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")?;
            Ok([prefix, tail].concat())
        })();
        let _sent = complete_tx.send(result);
    });
    let endpoint = format!("127.0.0.1:{}", backend.port());
    let base = praxis_core::config::Config::from_yaml(&format!(
        r#"
listeners:
  - name: test
    address: "127.0.0.1:{proxy_port}"
    filter_chains: [incoming]
filter_chains:
  - name: incoming
    filters:
      - filter: model_selection
        conditions:
          - when:
              methods: [POST]
              path: /v1/chat/completions
        mode: {mode}
      - filter: router
        routes:
          - path_prefix: "{path}"
            cluster: backend
      - filter: load_balancer
        clusters:
          - name: backend
            endpoints: ["{endpoint}"]
insecure_options:
  allow_private_endpoints: true
"#
    ))?;
    let mut yaml = serde_yaml::to_value(base)?;
    super::configure_mode(&mut yaml, mode);
    let config = praxis_core::config::Config::from_yaml(&serde_yaml::to_string(&yaml)?)?;
    let registry = super::selection_registry();
    let proxy = praxis_test_utils::start_proxy_with_registry(&config, &registry);
    let mut client = TcpStream::connect(proxy.addr())?;
    client.set_read_timeout(Some(Duration::from_secs(5)))?;
    write!(
        client,
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: 6\r\nConnection: close\r\n\r\nabc"
    )?;
    assert_eq!(
        rx.recv_timeout(Duration::from_secs(5))?,
        *b"abc",
        "non-chat bytes must reach upstream before end-of-stream"
    );
    client.write_all(b"def")?;
    let mut response = String::new();
    client.read_to_string(&mut response)?;
    assert_eq!(parse_status(&response), 200, "{response}");
    assert_eq!(
        complete_rx.recv_timeout(Duration::from_secs(5))??,
        expected,
        "upstream must receive the exact unmodified request body"
    );
    Ok(())
}
