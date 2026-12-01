"""Run one or more prompts through one full-model expert MR on EPYC."""
import argparse
import os
import shlex
import socket
import subprocess
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("work", type=Path, help="build directory with decode and remote server directory marker")
parser.add_argument("package", type=Path)
parser.add_argument("remote_package", help="absolute path to the verified copy on EPYC")
parser.add_argument("device", choices=["cpu","cuda"])
parser.add_argument("prompt", nargs="+")
parser.add_argument("--cache-mib", type=int, default=4096)
parser.add_argument("--tokens", type=int, default=8)
parser.add_argument("--paths", type=int, choices=[1,2], help="remote QPs (one by default, two in dual-source mode)")
parser.add_argument("--workers", type=int)
parser.add_argument("--dual-source", action="store_true", help="read experts from local O_DIRECT NVMe and remote DRAM together (two QPs)")
parser.add_argument("--split-granularity", choices=("whole", "half", "eighth"),
                    help="dual-source payload grid; default half, also enables dual-source mode")
parser.add_argument("--no-expert-decode-poll", action="store_true",
                    help="block on expert queues instead of polling during CUDA decode")
parser.add_argument("--repeat", type=int, default=1)
args = parser.parse_args()
mixed = args.dual_source or args.split_granularity is not None
if mixed and args.paths == 1:
    parser.error("dual-source mode requires two remote QPs")
args.paths = args.paths or (2 if mixed else 1)
if args.workers is not None and args.workers < 1:
    parser.error("--workers must be positive")
env = os.environ.copy()
env.pop("MOLLM_DUAL_SOURCE_GRID", None)
if mixed:
    env["MOLLM_DUAL_SOURCE_GRID"] = args.split_granularity or "half"
env.pop("MOLLM_ROCE_DUAL", None)
if args.no_expert_decode_poll:
    env["MOLLM_ROCE_DISABLE_DECODE_POLL"] = "1"
if args.paths == 2:
    env["MOLLM_ROCE_DUAL"] = "1"
ssh = ["ssh","-T","-o","BatchMode=yes",os.environ["ROCE_SSH_HOST"]]
serve = (args.work/"remote").read_text().strip() + "/serve"
desc = subprocess.check_output([*ssh,shlex.join([serve,args.remote_package,"--describe"])],text=True)
size, experts, layers, payload, pinned = map(int, desc.split())
if size != args.package.stat().st_size or not 0 < payload <= pinned:
    sys.exit("model size or remote expert layout mismatch")
if mixed and payload != experts * 2_780_160:
    sys.exit("dual-source benchmark calibration requires 2,780,160-byte experts")
limit = pinned + (64 << 20)
command = (f"sudo -n prlimit --pid $$ --memlock={limit}:{limit} && exec " +
           shlex.join((["env", "MOLLM_ROCE_DUAL=1"] if args.paths == 2 else []) + ["numactl","--interleave=all","--cpunodebind=4",serve,args.remote_package,"--experts"]))
print(f"package_bytes={size} experts={experts} regions={layers} payload_bytes={payload} mr_bytes={pinned}",flush=True)
def probe_link(client_ip, server_ip):
    # Probe from both ends even if the first direction has not yet recovered.
    for _ in range(3):
        reverse = subprocess.run([*ssh,f"ping -q -c3 -i0.2 -W2 -M do -s8972 {client_ip}"])
        forward = subprocess.run(["ping","-q","-c3","-i0.2","-W2","-M","do","-s8972",server_ip])
        if reverse.returncode == forward.returncode == 0:
            return
    sys.exit("jumbo link probe failed")
probe_link("10.200.0.1", "10.200.0.2")
if args.paths == 2: probe_link("10.200.0.5","10.200.0.6")
a,b = socket.socketpair()
with a,b:
    server = subprocess.Popen([*ssh,command],stdin=a,stdout=a)
    try:
        client = subprocess.Popen([args.work/"decode",args.device,"once",args.package,"--full",
                                   str(args.cache_mib),str(args.workers or (10 if mixed else args.paths)),str(args.tokens),str(args.repeat),*args.prompt],stdin=b,stdout=b,env=env)
        try:
            a.close()
            b.close()
            client_code = client.wait(timeout=900)
            server_code = server.wait(timeout=40)
        finally:
            if client.poll() is None: client.kill()
            client.wait()
    finally:
        if server.poll() is None: server.kill()
        server.wait()
if client_code or server_code:
    sys.exit(f"client={client_code} server={server_code}")
