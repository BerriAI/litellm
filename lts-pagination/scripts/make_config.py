"""usage: make_config.py <checkout>/litellm/proxy/dev_config.yaml <redis_port> <out>
Keeps the checkout's dev_config model_list unchanged and applies the #55121 peer-rig settings."""
import sys, yaml
src, port, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
cfg = yaml.safe_load(open(src))
gs = cfg.setdefault("general_settings", {})
gs["master_key"] = "os.environ/LITELLM_MASTER_KEY"
gs["coordination_redis"] = {"host": "127.0.0.1", "port": port}
gs["store_model_in_db"] = True
gs["mcp_internal_ip_ranges"] = ["127.0.0.1/32", "127.0.0.2/32"]
rs = cfg.setdefault("router_settings", {})
rs["redis_host"], rs["redis_port"] = "127.0.0.1", port
yaml.safe_dump(cfg, open(out, "w"), sort_keys=False)
