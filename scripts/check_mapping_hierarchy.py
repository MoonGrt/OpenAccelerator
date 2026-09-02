#!/usr/bin/env python3
"""Verify that a generated CNN RTL hierarchy implements its structure contract."""

import argparse
import json
import re
from pathlib import Path

MIGRATED_COMPONENTS = {
    "ActivationNode",
    "ConvNode",
    "LinearNode",
    "NormalizationNode",
    "PoolNode",
    "ReductionNode",
    "TensorNode",
}


def module_instance(rtl: str, module: str, instance: str) -> bool:
    return re.search(rf"\b{re.escape(module)}\s+{re.escape(instance)}\s*\(", rtl) is not None


def systemverilog_node(rtl: str, instance: str) -> bool:
    pattern = rf"\bOpenAccelCnnNode\s*#\s*\(.*?\)\s*{re.escape(instance)}\s*\("
    return re.search(pattern, rtl, re.DOTALL) is not None


def load_rtl(directory: Path) -> str:
    sources = sorted((*directory.rglob("*.sv"), *directory.rglob("*.v")))
    if not sources:
        raise ValueError(f"no RTL sources found below {directory}")
    return "\n".join(source.read_text(encoding="utf-8") for source in sources)


def check_linear_datapath(backend: str, rtl: str, entries: list[dict], ir: dict) -> None:
    """Ensure Linear arithmetic uses the IR-selected physical weight width."""
    if not any(entry["family"] == "linear" for entry in entries):
        return

    width = ir["matrix_weight_width"]
    if width not in {4, 8}:
        raise ValueError(f"unsupported matrix weight width {width}")

    if backend == "verilog":
        pattern = rf"\.WEIGHT_WIDTH\s*\(\s*{width}\s*\)"
    elif backend == "chisel":
        pattern = rf"io_weight\[{width - 1}:0\]"
    else:
        pattern = rf"weight_narrow\s*=\s*io_weight\[{width - 1}\s*:\s*0\]"

    if re.search(pattern, rtl) is None:
        raise ValueError(
            f"{backend} CNN Linear datapath does not expose the selected {width}-bit weight"
        )


def check_hierarchy(backend: str, structure_path: Path, ir_path: Path, rtl_directory: Path) -> None:
    structure = json.loads(structure_path.read_text(encoding="utf-8"))
    ir = json.loads(ir_path.read_text(encoding="utf-8"))
    mapping = structure["mapping"]
    rtl = load_rtl(rtl_directory)
    missing = []

    if mapping == "structural":
        entries = structure["nodes"]
    elif mapping == "shared":
        entries = structure["shared_engines"]
    else:
        raise ValueError(f"unsupported mapping {mapping!r}")

    for entry in entries:
        instance = entry["instance"]
        if backend == "verilog":
            present = systemverilog_node(rtl, instance)
        elif entry["component"] in MIGRATED_COMPONENTS:
            present = module_instance(rtl, entry["component"], instance)
        else:
            # Families still inside the Scala descriptor controller are checked
            # when they migrate to a dedicated component module.
            continue
        if not present:
            missing.append(f"{entry['component']} {instance}")

    if missing:
        raise ValueError("generated RTL is missing mapped instances: " + ", ".join(missing))

    check_linear_datapath(backend, rtl, entries, ir)

    if backend != "verilog":
        for component in MIGRATED_COMPONENTS:
            expected = sorted(
                entry["instance"] for entry in entries if entry["component"] == component
            )
            if component == "ConvNode":
                lanes = structure.get("conv_mac_lanes", 1)
                expected += [
                    f"{entry['instance']}_lane{lane}"
                    for entry in entries
                    if entry["component"] == component
                    for lane in range(1, lanes)
                ]
                expected.sort()
            if component == "ActivationNode":
                if mapping == "structural":
                    expected += [
                        f"{node['instance']}_fused_activation"
                        for node in structure["nodes"]
                        if node.get("fused_activation", -1) >= 0
                    ]
                else:
                    fused_families = {
                        node["family"]
                        for node in structure["nodes"]
                        if node.get("fused_activation", -1) >= 0
                    }
                    expected += [
                        f"{engine['instance']}_fused_activation"
                        for engine in structure["shared_engines"]
                        if engine["family"] in fused_families
                    ]
                expected.sort()
            actual = sorted(
                re.findall(rf"\b{re.escape(component)}\s+([A-Za-z_][A-Za-z0-9_$]*)\s*\(", rtl)
            )
            if actual != expected:
                raise ValueError(
                    f"{component} instances differ from mapping contract: "
                    f"expected {expected}, generated {actual}"
                )

        # A native Scala mapping has an independent controller for every
        # structural node, or one controller per shared family plus one for
        # each zero-copy view. This rejects the former global node-index loop
        # even when arithmetic components happen to have plausible names.
        controller_entries = (
            structure["nodes"]
            if mapping == "structural"
            else structure["shared_engines"]
            + [node for node in structure["nodes"] if node["family"] == "view"]
        )
        expected_controllers = sorted(
            f"{entry['instance']}_controller" for entry in controller_entries
        )
        actual_controllers = sorted(
            re.findall(
                r"\bCnnNodeEngine(?:_[0-9]+)?\s+([A-Za-z_][A-Za-z0-9_$]*)\s*\(",
                rtl,
            )
        )
        if actual_controllers != expected_controllers:
            raise ValueError(
                "native CNN controllers differ from mapping contract: "
                f"expected {expected_controllers}, generated {actual_controllers}"
            )
        legacy_markers = ("nodeIndex", "node_index", "nodeOpcodeTable", "node_opcode_table")
        present_markers = [marker for marker in legacy_markers if marker in rtl]
        if present_markers:
            raise ValueError(
                "CNN mapping contains legacy descriptor-loop markers: " + ", ".join(present_markers)
            )

    print(f"CNN mapping hierarchy: PASS ({backend}, {mapping}, {len(entries)} contract entries)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("verilog", "chisel", "spinal"), required=True)
    parser.add_argument("--structure", type=Path, required=True)
    parser.add_argument("--ir", type=Path, required=True)
    parser.add_argument("--rtl-dir", type=Path, required=True)
    args = parser.parse_args()
    check_hierarchy(args.backend, args.structure, args.ir, args.rtl_dir)


if __name__ == "__main__":
    main()
