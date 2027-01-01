use std::net::{IpAddr, Ipv4Addr};
use tokio::net::TcpListener;

#[derive(Clone, Copy)]
pub(super) struct Connection {
    local: Option<IpAddr>,
    port: u16,
    peer: IpAddr,
}

impl Connection {
    pub fn valid_origin(self, req: &axum::extract::Request) -> bool {
        let Some(ip) = self.local else { return false };
        let headers = req.headers();
        let single = |key: &'static str| -> Option<&str> {
            let mut values = headers.get_all(key).iter();
            let value = values.next()?.to_str().ok()?;
            values.next().is_none().then_some(value)
        };
        let Some(host) = single("host") else {
            return false;
        };
        let address = std::net::SocketAddr::new(ip, self.port);
        let matches = |value: &str| {
            value.eq_ignore_ascii_case(&address.to_string())
                || (ip.is_loopback()
                    && value.eq_ignore_ascii_case(&format!("localhost:{}", self.port)))
                || (self.port == 80
                    && (value.eq_ignore_ascii_case(address.to_string().trim_end_matches(":80"))
                        || (ip.is_loopback() && value.eq_ignore_ascii_case("localhost"))))
        };
        matches(host)
            && req
                .uri()
                .authority()
                .is_none_or(|a| a.as_str().eq_ignore_ascii_case(host))
            && (!headers.contains_key("origin")
                || single("origin")
                    .is_some_and(|origin| origin.eq_ignore_ascii_case(&format!("http://{host}"))))
            && (!headers.contains_key("sec-fetch-site")
                || single("sec-fetch-site").is_some_and(|v| !v.eq_ignore_ascii_case("cross-site")))
    }

    pub fn loopback(self) -> bool {
        self.peer.is_loopback() && self.local.is_some_and(|ip| ip.is_loopback())
    }
}

#[derive(Clone, Copy)]
struct Network {
    local: Ipv4Addr,
    mask: u32,
}

impl Network {
    fn contains(self, peer: Ipv4Addr) -> bool {
        (peer.to_bits() ^ self.local.to_bits()) & self.mask == 0
    }
}

fn lan(value: &str) -> Result<Network, String> {
    let (address, prefix) = value.split_once('/').ok_or("expected local IPv4/prefix")?;
    let local = address.parse::<Ipv4Addr>().map_err(|e| e.to_string())?;
    let prefix = prefix.parse::<u32>().map_err(|e| e.to_string())?;
    if !local.is_private() || !(1..=32).contains(&prefix) {
        return Err("expected a private IPv4 subnet".into());
    }
    let mask = u32::MAX << (32 - prefix);
    if !Ipv4Addr::from_bits(local.to_bits() & mask).is_private()
        || !Ipv4Addr::from_bits(local.to_bits() | !mask).is_private()
    {
        return Err("subnet extends outside private addresses".into());
    }
    Ok(Network { local, mask })
}

fn tailscale(value: &str) -> Result<Network, String> {
    let local = value.parse::<Ipv4Addr>().map_err(|e| e.to_string())?;
    if local.to_bits() >> 22 != Ipv4Addr::new(100, 64, 0, 0).to_bits() >> 22 {
        return Err("expected a Tailscale IPv4 address in 100.64.0.0/10".into());
    }
    Ok(Network {
        local,
        mask: u32::MAX << 22,
    })
}

#[derive(clap::Args, Clone, Copy, Default)]
pub(super) struct Trusted {
    /// In addition to loopback, listen only on the selected LAN and Tailscale IPs.
    #[arg(long)]
    pub bind_trusted: bool,
    /// Allow loopback clients without a bearer key even when SPUD_API_KEY is set.
    #[arg(long)]
    trust_loopback: bool,
    /// Allow key-free requests to this local private IPv4 address from its subnet.
    #[arg(long, value_name="LOCAL_IP/PREFIX", value_parser=lan)]
    trust_lan: Option<Network>,
    /// Allow key-free requests to this host's Tailscale IPv4 from 100.64.0.0/10.
    #[arg(long, value_name="LOCAL_IP", value_parser=tailscale)]
    trust_tailscale: Option<Network>,
}

impl Trusted {
    pub fn interfaces(self) -> impl Iterator<Item = Ipv4Addr> {
        [self.trust_lan, self.trust_tailscale]
            .into_iter()
            .flatten()
            .map(|network| network.local)
    }

    pub fn allows(self, conn: Connection) -> bool {
        if self.trust_loopback && conn.loopback() {
            return true;
        }
        let (Some(IpAddr::V4(local)), IpAddr::V4(peer)) = (conn.local, conn.peer) else {
            return false;
        };
        [self.trust_lan, self.trust_tailscale]
            .into_iter()
            .flatten()
            .any(|network| local == network.local && network.contains(peer))
    }
}

#[derive(Clone)]
pub(super) struct Budgets {
    local: std::sync::Arc<tokio::sync::Semaphore>,
    external: std::sync::Arc<tokio::sync::Semaphore>,
}
impl Budgets {
    pub(super) fn new(limit: usize) -> Self {
        Self {
            local: std::sync::Arc::new(tokio::sync::Semaphore::new(limit)),
            external: std::sync::Arc::new(tokio::sync::Semaphore::new(limit)),
        }
    }
    pub(super) fn listener(&self, ip: std::net::IpAddr) -> std::sync::Arc<tokio::sync::Semaphore> {
        if ip.to_canonical().is_loopback() {
            self.local.clone()
        } else {
            self.external.clone()
        }
    }
}

fn retry_accept(error: &std::io::Error) -> bool {
    use std::io::ErrorKind::*;
    matches!(
        error.kind(),
        ConnectionReset | ConnectionAborted | Interrupted | WouldBlock | Other | OutOfMemory
    ) || matches!(error.raw_os_error(), Some(10024 | 10055))
}

// Share one budget among external listeners. Hold each permit through the
// entire HTTP connection, including slow headers and streaming bodies.
pub(super) async fn serve(
    listener: TcpListener,
    router: axum::Router,
    slots: std::sync::Arc<tokio::sync::Semaphore>,
) -> std::io::Result<()> {
    use hyper_util::{
        rt::{TokioIo, TokioTimer},
        service::TowerToHyperService,
    };
    let mut last_error = None::<std::time::Instant>;
    loop {
        let (socket, peer) = match listener.accept().await {
            Ok(pair) => pair,
            Err(error) if retry_accept(&error) => {
                if last_error.is_none_or(|t| t.elapsed().as_secs() >= 5) {
                    eprintln!("Socket accept failed, retrying {error}");
                    last_error = Some(std::time::Instant::now());
                }
                tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                continue;
            }
            Err(error) => return Err(error),
        };
        let Ok(permit) = slots.clone().try_acquire_owned() else {
            continue;
        };
        let Ok(local) = socket.local_addr() else {
            continue;
        };
        let conn = Connection {
            local: Some(local.ip().to_canonical()),
            port: local.port(),
            peer: peer.ip().to_canonical(),
        };
        let app = router
            .clone()
            .layer(axum::Extension(axum::extract::ConnectInfo(conn)));
        tokio::spawn(async move {
            let _permit = permit;
            let _ = hyper::server::conn::http1::Builder::new()
                .timer(TokioTimer::new())
                .header_read_timeout(std::time::Duration::from_secs(10))
                .max_buf_size(64 * 1024)
                .serve_connection(TokioIo::new(socket), TowerToHyperService::new(app))
                .await;
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn external_connections_cannot_exhaust_local_budget() {
        let budgets = Budgets::new(1);
        let permit = budgets
            .listener("192.168.1.2".parse().unwrap())
            .try_acquire_owned()
            .unwrap();
        assert!(
            budgets
                .listener("100.80.0.1".parse().unwrap())
                .try_acquire_owned()
                .is_err()
        );
        assert!(
            budgets
                .listener("127.0.0.1".parse().unwrap())
                .try_acquire_owned()
                .is_ok()
        );
        drop(permit);
        for code in [10024, 10053, 10054, 10055] {
            assert!(retry_accept(&std::io::Error::from_raw_os_error(code)));
        }
        assert!(!retry_accept(&std::io::ErrorKind::InvalidInput.into()));
    }

    #[test]
    fn authority_is_listener_specific() {
        for (local, good, bad) in [
            ("::1", "[::1]:9000", "[::1]:9001"),
            ("127.0.0.1", "localhost:9000", "rebinding.invalid:9000"),
            ("192.168.1.3", "192.168.1.3:9000", "localhost:9000"),
            ("100.70.1.2", "100.70.1.2:9000", "100.70.1.3:9000"),
        ] {
            let conn = Connection {
                local: Some(local.parse().unwrap()),
                peer: local.parse().unwrap(),
                port: 9000,
            };
            let make = |host| {
                axum::http::Request::builder()
                    .header("host", host)
                    .body(axum::body::Body::empty())
                    .unwrap()
            };
            assert!(conn.valid_origin(&make(good)));
            assert!(!conn.valid_origin(&make(bad)));
        }
    }
    #[test]
    fn trusts_only_matching_socket_pairs() {
        let policy = Trusted {
            bind_trusted: true,
            trust_loopback: true,
            trust_lan: Some(lan("192.168.1.2/24").unwrap()),
            trust_tailscale: Some(tailscale("100.70.1.2").unwrap()),
        };
        assert_eq!(
            policy
                .interfaces()
                .map(|a| a.to_string())
                .collect::<Vec<_>>(),
            ["192.168.1.2", "100.70.1.2"]
        );
        let allowed = |local: &str, peer: &str| {
            let conn = Connection {
                port: 8888,
                local: Some(local.parse().unwrap()),
                peer: peer.parse().unwrap(),
            };
            assert!(!Trusted::default().allows(conn));
            policy.allows(conn)
        };
        assert!(allowed("127.0.0.1", "127.0.0.1"));
        assert!(allowed("::1", "::1"));
        assert!(allowed("192.168.1.2", "192.168.1.254"));
        assert!(allowed("100.70.1.2", "100.127.255.254"));
        assert!(!allowed("100.70.1.2", "100.128.0.1"));
        assert!(!allowed("192.168.1.2", "192.168.2.1"));
        assert!(!allowed("192.168.1.2", "100.70.1.3"));
        assert!(!allowed("100.70.1.2", "192.168.1.3"));
        assert!(!allowed("192.168.1.2", "203.0.113.4"));
        assert!(lan("192.168.1.2/0").is_err());
        assert!(lan("192.168.1.2/15").is_err());
        assert!(tailscale("192.168.1.2").is_err());
    }
}
