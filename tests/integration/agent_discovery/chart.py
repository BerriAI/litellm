import json
import subprocess
from tempfile import NamedTemporaryFile

import yaml

CHART = "litellm/deploy/helm/litellm"


def render(monolith: str, discovery: bool, *values: str) -> dict:
    command = [
        "helm",
        "template",
        "test",
        CHART,
        "--set",
        f"monolith.enabled={monolith}",
        "--set",
        "database.writer.passwordSecret.urlKey=url,database.writer.passwordSecret.name=pg",
        "--set",
        "masterKey.secretName=master",
    ]
    if discovery:
        command.extend(
            [
                "--set",
                "discovery.enabled=true,discovery.secretName=separate",
                "--set",
                "discovery.nodeSelector.pool=background,discovery.image=example.org/worker:v2",
                "--set",
                "discovery.sources.blue.provider=vertex_ai,discovery.sources.blue.region=us-east1",
                "--set",
                "discovery.sources.blue.project=demo-cloud,discovery.installation=71482c9a-46e5-4dec-be37-e1e9f41ea73f",
            ]
        )
    command.extend(values)
    return {
        (obj["kind"], obj["metadata"]["name"]): obj
        for obj in yaml.safe_load_all(subprocess.check_output(command))
        if obj
    }


for mode in ("true", "false"):
    before = render(mode, False)
    assert render(mode, False, "--set", "discovery.registry=legacy") == before
    assert render(mode, False, "--set", "discovery=legacy") == before
    assert render(mode, False, "--set-string", "discovery.enabled=false") == before
    after = render(mode, True)
    extra = after.keys() - before.keys()
    assert sorted(kind for kind, _ in extra) == ["Deployment", "Service", "ServiceAccount"]
    pod = next(after[key]["spec"]["template"] for key in extra if key[0] == "Deployment")
    assert pod["spec"]["automountServiceAccountToken"] is False
    for revision in (41, 42, 20261214, 9007199254740991):
        with NamedTemporaryFile("w", suffix=".yaml") as values:
            yaml.safe_dump({"discovery": {"revision": revision, "automountServiceAccountToken": True}}, values)
            values.flush()
            custom = render(mode, True, "-f", values.name)
        custom_spec = next(custom[key]["spec"]["template"]["spec"] for key in extra if key[0] == "Deployment")
        assert custom_spec["automountServiceAccountToken"] is True
        custom_env = custom_spec["containers"][0]["env"]
        assert next(entry["value"] for entry in custom_env if entry["name"] == "DISCOVERY_REVISION") == str(revision)
    assert pod["spec"]["nodeSelector"]["pool"] == "background"
    context = pod["spec"]["securityContext"]
    assert context["runAsNonRoot"] and "runAsUser" not in context
    assert context["seccompProfile"]["type"] == "RuntimeDefault"
    container = pod["spec"]["containers"][0]
    assert container["image"] == "example.org/worker:v2"
    workload = next(after[key] for key in extra if key[0] == "Deployment")
    strategy = workload["spec"]["strategy"]
    assert strategy["type"] == "RollingUpdate"
    assert strategy["rollingUpdate"] == {"maxUnavailable": 0, "maxSurge": 1}
    assert container["command"] == ["python", "-m", "litellm.proxy.agent_discovery"]
    assert container["readinessProbe"]["httpGet"] == {"path": "/ready", "port": "admin"}
    env = {v["name"]: v for v in container["env"]}
    assert json.loads(env["LITELLM_DISCOVERY_SOURCES"]["value"])["blue"]["project"] == "demo-cloud"
    assert env["DISCOVERY_REVISION"]["value"] == "1"
    assert env["DISCOVERY_INSTALLATION"]["value"] == "71482c9a-46e5-4dec-be37-e1e9f41ea73f"
    assert {v["valueFrom"]["secretKeyRef"]["name"] for v in env.values() if "valueFrom" in v} == {"separate"}
    for key, obj in before.items():
        if key[0] in {"Deployment", "StatefulSet", "Service", "HorizontalPodAutoscaler"}:
            assert obj == after[key], key
        if key[0] == "Service" and obj["spec"].get("selector"):
            assert not obj["spec"]["selector"].items() <= pod["metadata"]["labels"].items(), key

    assert "DISCOVERY_VIEW_TOKEN" not in env
    viewer = render(mode, True, "--set", "discovery.viewerEnabled=true")
    worker = next(viewer[key] for key in extra if key[0] == "Deployment")
    variables = worker["spec"]["template"]["spec"]["containers"][0]["env"]
    assert next(item for item in variables if item["name"] == "DISCOVERY_VIEW_TOKEN")["valueFrom"] == {
        "secretKeyRef": {"name": "separate", "key": "viewToken"}
    }

render(
    "true",
    True,
    "--set-json",
    'discovery.sources={"west":{"provider":"aws_agentcore","region":"us-west-2","role_arn":null,"project":null}}',
)

for region, partition in (("cn-north-1", "aws-cn"), ("us-gov-west-1", "aws-us-gov"), ("us-east-1", "aws")):
    source = {
        "provider": "aws_agentcore",
        "region": region,
        "role_arn": f"arn:{partition}:iam::123456789012:role/reader",
    }
    render("true", True, "--set-json", "discovery.sources=" + json.dumps({"west": source}))

for limits in (
    '{"cpu":1,"memory":"1Gi"}',
    '{"cpu":"0.25","memory":"512Mi"}',
    '{"cpu":".5","memory":"1Gi"}',
):
    render("true", True, "--set-json", "discovery.resources.limits=" + limits)

disabled = '{"cpu":0,"memory":"1Gi"}'
for flag in ([], ["--set", "discovery.enabled=false"]):
    assert render("true", False, *flag, "--set-json", "discovery.resources.limits=" + disabled) == render("true", False)

for invalid in (
    'secretName="bad_secret"',
    'secretName="bad..name"',
    'sources={"test":{"provider":"vertex_ai","region":"us-east1","project":"Finance_US.01"}}',
    'sources={"test":{"provider":"azure_foundry","account":"example","project":"a/b"}}',
    'sources={"test":{"provider":"aws_agentcore","region":null}}',
    'sources={"test":{"provider":"aws_agentcore","region":"us-east-1",'
    '"role_arn":"arn:aws-cn:iam::123456789012:role/reader"}}',
    'sources={"test":{"provider":"aws_agentcore","region":"us-gov-west-1",'
    '"role_arn":"arn:aws:iam::123456789012:role/reader"}}',
    'sources={"test":{"provider":"aws_agentcore","region":"cn-north-1",'
    '"role_arn":"arn:aws-us-gov:iam::123456789012:role/reader"}}',
    'sources={"test":{"provider":"vertex_ai","project":"demo-project"}}',
    'sources={"test":{"provider":"aws_agentcore","region":"us-east-1","interval_seconds":30}}',
    'sources={"test":{"provider":"azure_foundry","project":"lab","account":"lab","region":"us-east-1"}}',
    'sources={"bad name":{"provider":"aws_agentcore","region":"us-east-1"}}',
    'resources={"limits":{"cpu":"1garbage","memory":"1Gi"}}',
    'resources={"limits":{"cpu":"1","memory":" 1Gi "}}',
    "revision=0",
    'installation="not-a-uuid"',
    "sources=false",
    "sources=[]",
    'sources=""',
    "sources=0",
    'enabled="true"',
    "revision=9007199254740992",
    'resources={"limits":{"memory":"1Gi"}}',
    'resources={"limits":{"cpu":null,"memory":null}}',
    'resources={"limits":{"cpu":"0m","memory":"1Gi"}}',
    'resources={"limits":{"cpu":"500m","memory":0}}',
    'resources={"limits":{"cpu":"0.0","memory":"1Gi"}}',
):
    try:
        render(
            "true",
            False,
            "--set-json",
            'discovery={"enabled":true,"secretName":"worker","image":"example","installation":"71482c9a-46e5-4dec-be37-e1e9f41ea73f"}',
            "--set-json",
            "discovery." + invalid,
        )
    except subprocess.CalledProcessError:
        continue
    else:
        raise AssertionError(invalid)

for mode in ("true", "false"):
    installation = "71482c9a-46e5-4dec-be37-e1e9f41ea73f"
    for sources in [[], ["--set-json", "discovery.sources={}"]]:
        manifests = render(
            mode,
            False,
            "--set",
            f"discovery.enabled=true,discovery.secretName=separate,discovery.image=worker,discovery.installation={installation}",
            "--set",
            "discovery.revision=3",
            *sources,
        )
        pod = next(
            item["spec"]["template"]
            for (kind, name), item in manifests.items()
            if kind == "Deployment" and name.endswith("-discovery")
        )
        variables = {v["name"]: v.get("value") for v in pod["spec"]["containers"][0]["env"]}
        assert variables["DISCOVERY_INSTALLATION"] == installation
        assert json.loads(variables["LITELLM_DISCOVERY_SOURCES"]) == {}
        assert variables["DISCOVERY_REVISION"] == "3"


render(
    "true",
    True,
    "--set-json",
    'discovery.sources={"west":{"provider":"azure_foundry","account":"example","project":"Finance_US.01"}}',
)
