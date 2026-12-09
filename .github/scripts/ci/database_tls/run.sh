#!/usr/bin/env bash
set -euo pipefail
repo=$(git rev-parse --show-toplevel)
work=$(mktemp -d)
export PATH="$(pg_config --bindir):$PATH"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
port=$(python -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
cleanup() {
    if [[ -f "$work/data/postmaster.pid" ]]; then pg_ctl -D "$work/data" -m immediate -w stop; fi
    rm -rf "$work"
}
trap cleanup EXIT
cd "$work"
umask 077
initdb -D data -U matrix --auth=trust --no-locale >/dev/null
openssl req -x509 -newkey rsa:2048 -nodes -days 1 -subj '/CN=matrix CA' -keyout ca.key -out ca.pem 2>openssl.log
for pair in 'right localhost' 'wrong another.invalid' 'client matrix'; do
    read -r file name <<<"$pair"
    openssl req -new -newkey rsa:2048 -nodes -subj "/CN=$name" -keyout "$file.key" -out "$file.csr" 2>>openssl.log
    printf 'subjectAltName=DNS:%s\n' "$name" > extensions
    openssl x509 -req -in "$file.csr" -CA ca.pem -CAkey ca.key -CAcreateserial -days 1 -extfile extensions \
        -out "$file.crt" 2>>openssl.log
done
openssl req -x509 -newkey rsa:2048 -nodes -days 1 -subj '/CN=localhost' -addext 'subjectAltName=DNS:localhost' \
    -keyout self.key -out self.crt 2>>openssl.log
for server in plain self wrong right mutual; do
    tls=off
    cert=$server
    if [[ $server == plain || $server == mutual ]]; then cert=right; fi
    if [[ $server != plain ]]; then tls=on; fi
    if [[ $server == mutual ]]; then
        printf 'hostssl all matrix 127.0.0.1/32 cert\n' > data/pg_hba.conf
    else
        printf 'host all matrix 127.0.0.1/32 trust\n' > data/pg_hba.conf
    fi
    cat > data/postgresql.auto.conf <<EOF
listen_addresses = '127.0.0.1'
port = $port
unix_socket_directories = '$work'
ssl = $tls
ssl_cert_file = '$work/$cert.crt'
ssl_key_file = '$work/$cert.key'
ssl_ca_file = '$work/ca.pem'
EOF
    pg_ctl -D data -l postgres.log -w start
    python "$repo/.github/scripts/ci/database_tls/clients.py" "$server" "$port" "$work"
    pg_ctl -D data -m fast -w stop
done
