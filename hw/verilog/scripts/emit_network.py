#!/usr/bin/env python3
"""Emit a SystemVerilog descriptor package from neutral DAG IR v2."""
import argparse,json
from pathlib import Path
def arr(name,values):return f"  localparam integer {name} [0:{len(values)-1}] = '{{{', '.join(map(str,values))}}};"
def padded(shape):return list(shape)+[1]*(4-len(shape))
def main():
 p=argparse.ArgumentParser();p.add_argument("--ir",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args();ir=json.loads(a.ir.read_text());nodes=ir["nodes"];tensors=ir["tensors"];params=ir["parameter_tensors"]
 bases={x["id"]:x["element_offset"] for x in params}
 def node_values(fn):return [fn(n) for n in nodes]
 def binding(n,key):return bases.get(n.get("parameters",{}).get(key),-1)
 def attr(n,key,default=0):return n.get("attrs",{}).get(key,default)
 def pair(n,key,index,default=1):return attr(n,key,[default,default])[index]
 def rq(n,key,default=-1):return (n.get("requantize") or (n.get("attrs") if n["op"]=="requantize" else {})).get(key,default)
 array=ir["network_array"]
 lines=["// Generated from neutral IR v2; do not edit.","package OpenAccelDescriptorPkg;",f"  localparam integer OA_NODE_COUNT={len(nodes)};",f"  localparam integer OA_TENSOR_COUNT={len(tensors)};",f"  localparam integer OA_PARAM_COUNT={len(params)};",f"  localparam integer OA_INPUT_COUNT={ir['input_elements']};",f"  localparam integer OA_SCORE_COUNT={ir['score_count']};",f"  localparam integer OA_ARENA_WORDS={ir['activation_arena_words']};",f"  localparam integer OA_PARAM_ELEMENTS={max(1,ir['parameter_elements'])};",f"  localparam integer OA_OUTPUT_TENSOR={ir['output_tensor']};",f"  localparam integer OA_ARRAY_M={array['rows']};",f"  localparam integer OA_ARRAY_N={array['cols']};",f"  localparam integer OA_ARRAY_MAX_K={array['max_k']};"]
 for name,values in (("OA_T_OFF",[x["arena_offset"] for x in tensors]),("OA_T_E",[x["elements"] for x in tensors]),("OA_T_RANK",[len(x["shape"]) for x in tensors]),("OA_T_D0",[padded(x["shape"])[0] for x in tensors]),("OA_T_D1",[padded(x["shape"])[1] for x in tensors]),("OA_T_D2",[padded(x["shape"])[2] for x in tensors]),("OA_T_D3",[padded(x["shape"])[3] for x in tensors]),("OA_T_I32",[1 if x["dtype"]=="int32" else 0 for x in tensors])):lines.append(arr(name,values))
 for name,values in (("OA_P_BASE",[x["element_offset"] for x in params]),("OA_P_COUNT",[x["count"] for x in params]),("OA_P_WIDTH",[4 if x["dtype"]=="int32-le" else 1 for x in params]),("OA_P_SIGNED",[0 if x["dtype"]=="uint8" else 1 for x in params])):lines.append(arr(name,values))
 fields={
 "OA_OP":node_values(lambda n:n["opcode"]),"OA_IN0":node_values(lambda n:n["inputs"][0]),"OA_IN1":node_values(lambda n:n["inputs"][1] if len(n["inputs"])>1 else -1),"OA_OUT":node_values(lambda n:n["output"]),
 "OA_TRANSPOSE_A":node_values(lambda n:1 if attr(n,"transpose_a",False) else 0),"OA_TRANSPOSE_B":node_values(lambda n:1 if attr(n,"transpose_b",False) else 0),
 "OA_WEIGHT":node_values(lambda n:binding(n,"weight")),"OA_BIAS":node_values(lambda n:binding(n,"bias")),"OA_GAMMA":node_values(lambda n:binding(n,"gamma")),"OA_BETA":node_values(lambda n:binding(n,"beta")),"OA_VALUE":node_values(lambda n:binding(n,"value")),
 "OA_KH":node_values(lambda n:pair(n,"kernel",0)),"OA_KW":node_values(lambda n:pair(n,"kernel",1)),"OA_SH":node_values(lambda n:pair(n,"stride",0)),"OA_SW":node_values(lambda n:pair(n,"stride",1)),"OA_GROUPS":node_values(lambda n:attr(n,"groups",1)),"OA_OUT_FEATURES":node_values(lambda n:attr(n,"out_features",0)),"OA_PARAMETER":node_values(lambda n:attr(n,"parameter",attr(n,"output_scale",0))),"OA_AXIS":node_values(lambda n:attr(n,"axis",-1)),
 "OA_PERM0":node_values(lambda n:(attr(n,"order",[0,1,2,3])+[0,1,2,3])[0]),"OA_PERM1":node_values(lambda n:(attr(n,"order",[0,1,2,3])+[0,1,2,3])[1]),"OA_PERM2":node_values(lambda n:(attr(n,"order",[0,1,2,3])+[0,1,2,3])[2]),"OA_PERM3":node_values(lambda n:(attr(n,"order",[0,1,2,3])+[0,1,2,3])[3]),
 "OA_RQ_SHIFT":node_values(lambda n:bases.get(rq(n,"shift"),-1)),"OA_RQ_MULT":node_values(lambda n:rq(n,"multiplier",0)),"OA_RQ_RIGHT":node_values(lambda n:rq(n,"right_shift",0)),"OA_RQ_DIV":node_values(lambda n:rq(n,"divisor",0))}
 for name,values in fields.items():lines.append(arr(name,values))
 gelu=", ".join((f"8'sd{x}" if x>=0 else f"-8'sd{-x}") for x in ir["gelu_q4_lut"]);soft=", ".join(f"16'd{x}" for x in ir["softmax_q7_lut"]);lines.append(f"  localparam logic signed [7:0] OA_GELU [0:255]='{{{gelu}}};");lines.append(f"  localparam logic [15:0] OA_SOFTMAX [0:255]='{{{soft}}};");lines.extend(["endpackage",""]);a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text("\n".join(lines));return 0
if __name__=="__main__":raise SystemExit(main())
