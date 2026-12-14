#!/bin/bash
set -euo pipefail
umask 077
export DEBIAN_FRONTEND=noninteractive
export AWS_DEFAULT_REGION=us-east-1
shutdown -h +235 'Temporary discovery demo expires'
id shrey-demo-host >/dev/null 2>&1 || useradd --system -m -s /bin/bash shrey-demo-host
d=/opt/shrey-demo-host
install -o shrey-demo-host -g shrey-demo-host -d -m 700 "$d"
cd "$d"
apt-get -o Acquire::Retries=3 update -qy
apt-get -o Acquire::Retries=3 install -yq python3-venv python3-boto3 postgresql
systemctl enable --now postgresql
runuser -u postgres -- createuser --no-createdb --no-superuser --no-createrole shrey-demo-host
runuser -u postgres -- createdb -O shrey-demo-host shrey-demo-inventory
/usr/bin/python3 - <<'PY'
import boto3,hashlib,pathlib,time,zipfile
for i in range(15):
    try:
        body=boto3.client('s3',region_name="us-east-1").get_object(Bucket="BUCKET_NAME",Key="shrey-demo-host.zip")["Body"].read()
        break
    except Exception:
        if i==14: raise
        time.sleep(6)
if hashlib.sha256(body).hexdigest()!="HOST_DIGEST":raise SystemExit(1)
pathlib.Path('host.zip').write_bytes(body)
with zipfile.ZipFile('host.zip') as z: z.extractall()
PY
echo 'RUNTIME_ARNS' >runtimes.json
echo 'EXPIRY' >expires
chown -R shrey-demo-host:shrey-demo-host "$d"
runuser -u shrey-demo-host -- python3 -m venv .venv
runuser -u shrey-demo-host -- .venv/bin/python -m pip install --no-cache-dir --disable-pip-version-check -r requirements.txt ./litellm-*.whl
cat >/etc/systemd/system/shrey-demo-host.service <<'UNIT'
[Unit]
After=network-online.target postgresql.service
[Service]
User=shrey-demo-host
WorkingDirectory=/opt/shrey-demo-host
ExecStart=/opt/shrey-demo-host/.venv/bin/python host.py
NoNewPrivileges=yes
PrivateTmp=true
UMask=0077
Restart=on-failure
RestartSec=8
[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable --now shrey-demo-host.service
