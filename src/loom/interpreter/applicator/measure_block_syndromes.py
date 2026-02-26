"""
Copyright 2024 Entropica Labs Pte Ltd

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

"""

import logging

from loom.eka import Circuit
from loom.eka.syndrome_circuit import build_distributed_ghz_syndrome_circuit
from loom.eka.operations import MeasureBlockSyndromes

from .generate_syndromes import generate_syndromes
from .generate_detectors import generate_detectors
from ..interpretation_step import InterpretationStep


logging.basicConfig(format="%(name)s - %(levelname)s - %(message)s")
log = logging.getLogger(__name__)


def measureblocksyndromes(
    interpretation_step: InterpretationStep,
    operation: MeasureBlockSyndromes,
    same_timeslice: bool,
    debug_mode: bool,  # pylint: disable=unused-argument
) -> InterpretationStep:
    """
    Measure the syndromes of all stabilizers in a block.

    The algorithm is the following:
    - A.) Begin MeasureBlockSyndromes composite operation session

    - B.) Get stabilizers and syndrome circuit templates from the block
        - B.1) Get the stabilizers from the block
        - B.2) Get the stabilizer circuit templates from the block 
        
    - C.) Resolve circuits with actual channels (quantum and classical)
        - C.1) Find the channels for the qubits (create them if they don't exist) and \
        keep track of these in the right order
        - C.2) Get the classical bit labels from the syndrome circuit

    - D.) For each cycle:
        - D.1) Create classical channels and measurement records
        - D.2) Clone syndrome circuits and remap channels
        - D.3) Weave circuits together into a single time slice
            - NOTE: We currently assume that the circuits are constructed in order, 
              this is the responsibility of the user
        - D.4) Append woven circuit to interpretation step
        - D.5) Generate new syndromes for the stabilizers
        - D.6) Create new detectors for the syndromes
        - D.7) Update interpretation step with syndromes and detectors

    - E.) End MeasureBlockSyndromes composite operation session and append circuit

    Parameters
    ----------
    interpretation_step : InterpretationStep
        Interpretation step containing the block from which the 
        syndrome should be measured.
    operation : MeasureBlockSyndromes
        Syndrome measurement operation description.
    same_timeslice : bool
        Flag indicating whether the operation is part of the same timestep as the
        previous operation.
    debug_mode : bool
        Flag indicating whether the interpretation should be done in debug mode.
        Activating debug mode will enable commutation validation for Block.

    Returns
    -------
    InterpretationStep
        Interpretation step after the syndrome measurement operation.
    """

    # A.) Begin MeasureBlockSyndromes composite operation session
    interpretation_step.begin_composite_operation_session_MUT(
        same_timeslice=same_timeslice,
        circuit_name=(
            f"measure {operation.input_block_name} syndromes "
            f"{operation.n_cycles} time(s)"
        ),
    )

    # B.) Get stabilizers and syndrome circuit templates from the block
    # B.1) Get the stabilizers from the block
    block = interpretation_step.get_block(operation.input_block_name)
    stabilizers = block.stabilizers

    # B.2) Get the stabilizer circuit templates from the block
    syndrome_circuit_uuids = [
        block.stabilizer_to_circuit[stabilizer.uuid] for stabilizer in stabilizers
    ]
    syndrome_circuits_templates = [
        syndrome_circuit
        for id in syndrome_circuit_uuids
        for syndrome_circuit in block.syndrome_circuits
        if syndrome_circuit.uuid == id
    ]

    # C.) Resolve circuits with actual channels (quantum and classical)
    lattice = interpretation_step.lattice
    subgrid_map = lattice.subgrid_map if lattice and lattice.subgrid_map else None

    def get_subgrid_id(coord: tuple[int, ...]) -> int | None:
        if not subgrid_map:
            return None
        return subgrid_map.get(coord)

    stabilizer_infos = []
    for stabilizer in stabilizers:
        data_subgrid_ids = [get_subgrid_id(q) for q in stabilizer.data_qubits]
        if any(subgrid_id is None for subgrid_id in data_subgrid_ids):
            distinct_subgrids = []
        else:
            distinct_subgrids = []
            for subgrid_id in data_subgrid_ids:
                if subgrid_id not in distinct_subgrids:
                    distinct_subgrids.append(subgrid_id)

        is_distributed = (
            len(distinct_subgrids) > 1 and len(stabilizer.ancilla_qubits) > 1
        )
        if not stabilizer.ancilla_qubits:
            raise ValueError(
                f"Stabilizer {stabilizer.uuid} has no ancilla qubits assigned."
            )

        if is_distributed:
            ancilla_by_subgrid = {}
            for ancilla in stabilizer.ancilla_qubits:
                ancilla_subgrid = get_subgrid_id(ancilla)
                if ancilla_subgrid is None:
                    raise ValueError(
                        "Distributed stabilizer requires ancilla sub-grid ids. "
                        f"Missing for ancilla {ancilla}."
                    )
                if ancilla_subgrid not in ancilla_by_subgrid:
                    ancilla_by_subgrid[ancilla_subgrid] = ancilla

            missing = [
                subgrid_id
                for subgrid_id in distinct_subgrids
                if subgrid_id not in ancilla_by_subgrid
            ]
            if missing:
                raise ValueError(
                    "Distributed stabilizer is missing ancillas for subgrids: "
                    f"{missing}"
                )

            ancillas = tuple(ancilla_by_subgrid[subgrid_id] for subgrid_id in distinct_subgrids)
            subgrid_index = {subgrid_id: idx for idx, subgrid_id in enumerate(distinct_subgrids)}
            data_groups = [[] for _ in distinct_subgrids]
            for qubit, pauli_char, subgrid_id in zip(
                stabilizer.data_qubits,
                stabilizer.pauli,
                data_subgrid_ids,
                strict=True,
            ):
                data_groups[subgrid_index[subgrid_id]].append((qubit, pauli_char))
        else:
            ancillas = (stabilizer.ancilla_qubits[0],)
            data_groups = None

        stabilizer_infos.append(
            {
                "distributed": is_distributed,
                "ancillas": ancillas,
                "data_groups": data_groups,
            }
        )

    # C.1) Find the channels for the qubits (create them if they don't exist)
    #       and keep track of these in the right order
    stabilizer_channels = []
    for stabilizer, info in zip(stabilizers, stabilizer_infos, strict=True):
        data_channels = [
            interpretation_step.get_channel_MUT(q, "quantum")
            for q in map(str, stabilizer.data_qubits)
        ]
        ancilla_channels = [
            interpretation_step.get_channel_MUT(str(q), "quantum")
            for q in info["ancillas"]
        ]
        if info["distributed"]:
            data_groups = [
                [
                    (interpretation_step.get_channel_MUT(str(q), "quantum"), pauli_char)
                    for q, pauli_char in group
                ]
                for group in info["data_groups"]
            ]
        else:
            data_groups = None

        stabilizer_channels.append(
            {
                "data_channels": data_channels,
                "ancilla_channels": ancilla_channels,
                "data_groups": data_groups,
            }
        )

    # C.2) Get the classical bit labels from the syndrome circuit
    cbit_labels = [
        [str(q) for q in info["ancillas"]] for info in stabilizer_infos
    ]

    # D.) For each cycle
    for idx in range(operation.n_cycles):
        # D.1) Create classical channels and measurement records
        cbit_channels, measurements = [], []
        for each_cbit_label in cbit_labels:
            cbits_for_stab = []
            cbit_chans_for_stab = []
            for label in each_cbit_label:
                cbit = interpretation_step.get_new_cbit_MUT("c_" + label)
                cbit_chans_for_stab.append(
                    interpretation_step.get_channel_MUT(
                        f"{cbit[0]}_{str(cbit[1])}", "classical"
                    )
                )
                cbits_for_stab.append(cbit)
            cbit_channels.append(cbit_chans_for_stab)
            measurements.append(tuple(cbits_for_stab))
        measurements = tuple(measurements)

        # D.2) Clone syndrome circuits and remap channels
        mapped_syndrome_circuits = []
        for idx, syndrome_circuit in enumerate(syndrome_circuits_templates):
            info = stabilizer_infos[idx]
            channels = stabilizer_channels[idx]
            if info["distributed"]:
                circuit = build_distributed_ghz_syndrome_circuit(
                    name=f"{syndrome_circuit.name}_distributed",
                    ancilla_channels=channels["ancilla_channels"],
                    data_groups=channels["data_groups"],
                    cbit_channels=cbit_channels[idx],
                )
            else:
                circuit = syndrome_circuit.circuit.clone(
                    channels["data_channels"]
                    + channels["ancilla_channels"]
                    + [cbit_channels[idx][0]]
                )
            mapped_syndrome_circuits.append(circuit)

        # D.3) Weave circuits together into a single time slice
        has_distributed = any(info["distributed"] for info in stabilizer_infos)
        if has_distributed:
            woven_circuit_seq = []
            for circuit in mapped_syndrome_circuits:
                woven_circuit_seq.extend(circuit.circuit)
        else:
            max_len = max(
                len(each_syndrome_circuit.circuit)
                for each_syndrome_circuit in mapped_syndrome_circuits
            )
            padded_circuits = []
            for each_syndrome_circuit in mapped_syndrome_circuits:
                if len(each_syndrome_circuit.circuit) < max_len:
                    padded_seq = each_syndrome_circuit.circuit + ((),) * (
                        max_len - len(each_syndrome_circuit.circuit)
                    )
                    padded_circuits.append(
                        Circuit(
                            name=each_syndrome_circuit.name,
                            circuit=padded_seq,
                            channels=each_syndrome_circuit.channels,
                        )
                    )
                else:
                    padded_circuits.append(each_syndrome_circuit)

            woven_circuit_seq = []
            for i in range(max_len):
                time_slice = [
                    gate
                    for circuit in padded_circuits
                    for gate in circuit.circuit[i]
                ]
                woven_circuit_seq.append(tuple(time_slice))

        # D.4) Append woven circuit to interpretation step
        interpretation_step.append_circuit_MUT(
            Circuit(
                name=f"measure {block.unique_label} syndromes - cycle {idx}",
                circuit=tuple(woven_circuit_seq),
            ),
            same_timeslice=False,
        )

        # D.5) Generate new syndromes for the stabilizers
        new_syndromes = generate_syndromes(
            interpretation_step,
            stabilizers,
            block,
            measurements,
        )

        # D.6) Create new detectors for the syndromes
        new_detectors = generate_detectors(interpretation_step, new_syndromes)

        # D.7) Update interpretation step with syndromes and detectors
        interpretation_step.append_syndromes_MUT(new_syndromes)
        interpretation_step.append_detectors_MUT(new_detectors)

    # E.) End MeasureBlockSyndromes composite operation session and append circuit
    woven_circuit = interpretation_step.end_composite_operation_session_MUT()
    interpretation_step.append_circuit_MUT(woven_circuit, same_timeslice)

    # For debugging purposes, unroll and log the final circuit
    unrolled_woven_circuit = Circuit(
        name=woven_circuit.name, circuit=Circuit.unroll(woven_circuit)
    )
    log.debug(unrolled_woven_circuit.detailed_str())

    return interpretation_step
