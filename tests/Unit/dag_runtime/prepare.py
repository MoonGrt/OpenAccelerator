#!/usr/bin/env python3
"""Create deterministic artifacts for the branch/Concat/transpose RTL fixture."""
import hashlib,json,struct,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/"sw/runtime"))
from config import load_json,network_sha,validate_network

config=validate_network(load_json(HERE/"network.json"));blob=bytes(6);params=HERE/"build/params";params.mkdir(parents=True,exist_ok=True)
(params/"parameters.bin").write_bytes(blob)
manifest={"artifact_schema":2,"schema_version":2,"architecture":"DagRuntimeFixture","network_sha256":network_sha(config),"file":"parameters.bin","byte_size":len(blob),"sha256":{"parameters.bin":hashlib.sha256(blob).hexdigest()},"tensors":[{"count":6,"dtype":"int8","id":0,"name":"zero","shape":[6],"offset_bytes":0,"byte_size":6}]}
(params/"manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
(HERE/"build/inputs.i8").write_bytes(bytes((1,2,3,4,5,6)))
(HERE/"build/expected.bin").write_bytes(b"OAO1"+struct.pack("<IIiiHH",1,2,71,92,1,0))
