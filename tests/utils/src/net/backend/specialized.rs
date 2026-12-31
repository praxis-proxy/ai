// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024 Praxis Contributors

//! Shared TCP server utilities for test backends.

use std::{
    io::{Read as _, Write as _},
    net::TcpStream,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

/// Start a backend that returns different responses on each call.
///
/// Each entry in `responses` is `(status, body)`. After all entries
/// are exhausted, the backend returns 500 with `exhausted`.
///
/// # Panics
///
/// Panics if the server fails to bind.
pub fn start_stateful_backend(responses: Vec<(u16, String)>) -> StatefulBackendGuard {
    let state = Arc::new(Mutex::new(responses));
    let requests = Arc::new(Mutex::new(Vec::new()));
    let captured_requests = Arc::clone(&requests);

    let guard = spawn_tcp_server_with_shutdown(move |mut stream| {
        stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let headers = read_until_headers_complete(&mut stream);
        captured_requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(headers);

        let response = next_stateful_response(&state);
        let _sent = stream.write_all(response.as_bytes());
    });

    StatefulBackendGuard { guard, requests }
}

/// Pop and encode the next response for a stateful test backend.
fn next_stateful_response(responses: &Mutex<Vec<(u16, String)>>) -> String {
    let mut queue = responses.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (status, body) = if queue.is_empty() {
        (500_u16, "exhausted".to_owned())
    } else {
        queue.remove(0)
    };
    let reason = super::simple::reason_phrase(status);
    format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\
         Server: praxis-stateful-backend\r\n\
         \r\n\
         {body}",
        body.len()
    )
}

/// Start a backend that waits `delay` before responding.
#[expect(clippy::disallowed_methods, reason = "blocking thread, not async")]
pub fn start_slow_backend(body: &str, delay: Duration) -> u16 {
    let body = body.to_owned();
    spawn_tcp_server(move |mut stream| {
        let mut buf = [0_u8; 4096];
        let _bytes = stream.read(&mut buf);
        std::thread::sleep(delay);
        let _sent = write_http_response(&mut stream, &body);
    })
}

/// Start a backend that answers every request on a connection with `body`
/// after `delay`, keeping the connection open for reuse until the client
/// closes it.
#[expect(clippy::disallowed_methods, reason = "blocking thread, not async")]
pub fn start_keepalive_backend(body: &str, delay: Duration) -> BackendGuard {
    let body = body.to_owned();
    spawn_tcp_server_with_shutdown(move |mut stream| {
        loop {
            let request = read_until_headers_complete(&mut stream);
            if !request.contains("\r\n\r\n") {
                return;
            }
            std::thread::sleep(delay);
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{body}",
                body.len()
            );
            if stream.write_all(response.as_bytes()).is_err() {
                return;
            }
        }
    })
}

/// Spawn a raw TCP server that calls `handler` in a new
/// thread for each accepted connection. Returns the port.
pub(crate) fn spawn_tcp_server(handler: impl Fn(TcpStream) + Send + Clone + 'static) -> u16 {
    let (listener, port) = crate::net::port::bind_unique_port();

    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let handler = handler.clone();
            std::thread::spawn(move || handler(stream));
        }
    });

    port
}

/// RAII guard that shuts down a backend spawned by
/// `spawn_tcp_server_with_shutdown` when dropped.
pub struct BackendGuard {
    /// The port the backend is listening on.
    port: u16,

    /// Shared flag signalling the listener loop to exit.
    shutdown: Arc<AtomicBool>,
}

/// Stateful backend guard with captured request headers.
pub struct StatefulBackendGuard {
    /// Inner backend guard that shuts down the listener on drop.
    guard: BackendGuard,
    /// Raw request headers, in arrival order.
    requests: Arc<Mutex<Vec<String>>>,
}

impl StatefulBackendGuard {
    /// The allocated port number.
    pub fn port(&self) -> u16 {
        self.guard.port()
    }

    /// Return the captured requests in arrival order.
    pub fn requests(&self) -> Vec<String> {
        self.requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

impl BackendGuard {
    /// The allocated port number.
    pub fn port(&self) -> u16 {
        self.port
    }
}

impl Drop for BackendGuard {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        _ = TcpStream::connect(format!("127.0.0.1:{}", self.port));
    }
}

/// Spawn a raw TCP server with a shutdown guard. The
/// listener loop exits when the returned [`BackendGuard`]
/// is dropped.
///
/// # Panics
/// Panics if the loopback listener cannot be bound.
pub fn spawn_tcp_server_with_shutdown(handler: impl Fn(TcpStream) + Send + Clone + 'static) -> BackendGuard {
    let (listener, port) = crate::net::port::bind_unique_port();
    let shutdown = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&shutdown);

    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            if flag.load(Ordering::Acquire) {
                break;
            }
            let handler = handler.clone();
            std::thread::spawn(move || handler(stream));
        }
    });

    BackendGuard { port, shutdown }
}

/// Read from a TCP stream until the HTTP header terminator
/// (`\r\n\r\n`) is received. Returns the raw request as a
/// string. Prevents partial-read flakiness under load.
pub(crate) fn read_until_headers_complete(stream: &mut TcpStream) -> String {
    let mut data = Vec::new();
    let mut buf = [0_u8; 4096];

    loop {
        match stream.read(&mut buf) {
            Ok(0) | Err(_) => break,
            Ok(n) => data.extend_from_slice(&buf[..n]),
        }
        if data.windows(4).any(|w| w == b"\r\n\r\n") {
            break;
        }
    }

    String::from_utf8_lossy(&data).into_owned()
}

/// Extract Content-Length from raw HTTP headers.
pub(crate) fn parse_content_length(headers: &str) -> usize {
    headers
        .lines()
        .find(|l| l.to_lowercase().starts_with("content-length:"))
        .and_then(|l| l.split_once(':').map(|(_, v)| v))
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(0)
}

/// Write a minimal HTTP 200 response with the given body.
pub(crate) fn write_http_response(stream: &mut TcpStream, body: &str) -> std::io::Result<()> {
    let response = format!(
        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(response.as_bytes())
}
