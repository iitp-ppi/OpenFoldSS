# Copyright 2021 AlQuraishi Laboratory
# Copyright 2021 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
from typing import Any, Mapping, MutableMapping, Optional, Sequence

import numpy as np
import torch

from msa_optimize_openfold.data import msa_identifiers, parsers, templates
from msa_optimize_openfold.data.templates import CustomHitFeaturizer, empty_template_feats
from msa_optimize_openfold.np import residue_constants

FeatureDict = MutableMapping[str, np.ndarray]


def make_template_features(
    input_sequence: str,
    hits: Sequence[Any],
    template_featurizer: Any,
) -> FeatureDict:
    hits_cat = sum(hits.values(), [])
    if template_featurizer is None or (
        len(hits_cat) == 0 and not isinstance(template_featurizer, CustomHitFeaturizer)
    ):
        template_features = empty_template_feats(len(input_sequence))
    else:
        templates_result = template_featurizer.get_templates(
            query_sequence=input_sequence,
            hits=hits_cat,
        )
        template_features = templates_result.features

    return template_features


def make_sequence_features(
    sequence: str, description: str, num_res: int
) -> FeatureDict:
    """Construct a feature dict of sequence features."""
    features = {}
    features["aatype"] = residue_constants.sequence_to_onehot(
        sequence=sequence,
        mapping=residue_constants.restype_order_with_x,
        map_unknown_to_x=True,
    )
    features["between_segment_residues"] = np.zeros((num_res,), dtype=np.int32)
    features["domain_name"] = np.array(
        [description.encode("utf-8")], dtype=object
    )
    features["residue_index"] = np.array(range(num_res), dtype=np.int32)
    features["seq_length"] = np.array([num_res] * num_res, dtype=np.int32)
    features["sequence"] = np.array(
        [sequence.encode("utf-8")], dtype=object
    )
    return features


def make_msa_features(msas: Sequence[parsers.Msa]) -> FeatureDict:
    """Encode aligned sequences, keeping the first occurrence of each sequence.

    Args:
        msas (Sequence[parsers.Msa]): Parsed alignments in input order, with
            aligned sequences, deletion rows and sequence descriptions.

    Returns:
        dict[str, numpy.ndarray]: Integer MSA and deletion arrays [N, L],
        alignment counts [L] and species identifiers [N], where N is the
        number of distinct sequences and L is the aligned query length.

    Raises:
        ValueError: The list of alignments or one of its alignments is empty.
        KeyError: A residue symbol has no HHblits integer encoding.
    """
    if not msas:
        raise ValueError("At least one MSA must be provided.")

    int_msa = []
    deletion_matrix = []
    species_ids = []
    seen_sequences = set()
    for msa_index, msa in enumerate(msas):
        if not msa:
            raise ValueError(
                f"MSA {msa_index} must contain at least one sequence."
            )
        for sequence_index, sequence in enumerate(msa.sequences):
            if sequence in seen_sequences:
                continue
            seen_sequences.add(sequence)
            int_msa.append(
                [residue_constants.HHBLITS_AA_TO_ID[res] for res in sequence]
            )

            deletion_matrix.append(msa.deletion_matrix[sequence_index])
            identifiers = msa_identifiers.get_identifiers(
                msa.descriptions[sequence_index]
            )
            species_ids.append(identifiers.species_id.encode('utf-8'))

    num_res = len(msas[0].sequences[0])
    num_alignments = len(int_msa)
    features = {}
    features["deletion_matrix_int"] = np.array(deletion_matrix, dtype=np.int32)
    features["msa"] = np.array(int_msa, dtype=np.int32)
    features["num_alignments"] = np.array(
        [num_alignments] * num_res, dtype=np.int32
    )
    features["msa_species_identifiers"] = np.array(species_ids, dtype=object)
    return features


def make_dummy_msa_obj(input_sequence) -> parsers.Msa:
    deletion_matrix = [[0 for _ in input_sequence]]
    return parsers.Msa(sequences=[input_sequence],
                       deletion_matrix=deletion_matrix,
                       descriptions=['dummy'])


# Generate 1-sequence MSA features having only the input sequence
def make_dummy_msa_feats(input_sequence) -> FeatureDict:
    msa_data_obj = make_dummy_msa_obj(input_sequence)
    return make_msa_features([msa_data_obj])


class DataPipeline:
    """Assemble raw sequence, alignment and template features.

    Args:
        template_featurizer (TemplateHitFeaturizer or None): Template feature
            generator. The bundled example passes None for template-free inference.
        alignment_filenames (Sequence[str], optional): Ordered filenames for
            reading unpacked MSAs. The default (None) uses the directory listing.
    """
    def __init__(
        self,
        template_featurizer: Optional[templates.TemplateHitFeaturizer],
        alignment_filenames: Optional[Sequence[str]] = None,
    ):
        self.template_featurizer = template_featurizer
        self.alignment_filenames = alignment_filenames

    def _parse_msa_data(
        self,
        alignment_dir: str,
        alignment_index: Optional[Any] = None
    ) -> Mapping[str, Any]:
        msa_data = {}
        if alignment_index is not None:
            fp = open(os.path.join(alignment_dir, alignment_index["db"]), "rb")

            def read_msa(start, size):
                fp.seek(start)
                msa = fp.read(size).decode("utf-8")
                return msa

            for (name, start, size) in alignment_index["files"]:
                filename, ext = os.path.splitext(name)

                if ext == ".a3m":
                    msa = parsers.parse_a3m(
                        read_msa(start, size)
                    )
                # The "hmm_output" exception is a crude way to exclude
                # multimer template hits.
                # Multimer "uniprot_hits" processed separately.
                elif ext == ".sto" and filename not in ["uniprot_hits", "hmm_output"]:
                    msa = parsers.parse_stockholm(read_msa(start, size))
                else:
                    continue

                msa_data[name] = msa

            fp.close()
        else:
            filenames = self.alignment_filenames if self.alignment_filenames is not None else os.listdir(alignment_dir)
            for f in filenames:
                path = os.path.join(alignment_dir, f)
                filename, ext = os.path.splitext(f)

                if ext == ".a3m":
                    with open(path, "r") as fp:
                        msa = parsers.parse_a3m(fp.read())
                elif ext == ".sto" and filename not in ["uniprot_hits", "hmm_output"]:
                    with open(path, "r") as fp:
                        msa = parsers.parse_stockholm(
                            fp.read()
                        )
                else:
                    continue

                msa_data[f] = msa

        return msa_data

    def _parse_template_hit_files(
        self,
        alignment_dir: str,
        input_sequence: str,
        alignment_index: Optional[Any] = None
    ) -> Mapping[str, Any]:
        all_hits = {}
        if(alignment_index is not None):
            fp = open(os.path.join(alignment_dir, alignment_index["db"]), 'rb')

            def read_template(start, size):
                fp.seek(start)
                return fp.read(size).decode("utf-8")

            for (name, start, size) in alignment_index["files"]:
                ext = os.path.splitext(name)[-1]

                if(ext == ".hhr"):
                    hits = parsers.parse_hhr(read_template(start, size))
                    all_hits[name] = hits
                elif(name == "hmmsearch_output.sto"):
                    hits = parsers.parse_hmmsearch_sto(
                        read_template(start, size),
                        input_sequence,
                    )
                    all_hits[name] = hits

            fp.close()
        else:
            for f in os.listdir(alignment_dir):
                path = os.path.join(alignment_dir, f)
                ext = os.path.splitext(f)[-1]

                if(ext == ".hhr"):
                    with open(path, "r") as fp:
                        hits = parsers.parse_hhr(fp.read())
                    all_hits[f] = hits
                elif(f == "hmm_output.sto"):
                    with open(path, "r") as fp:
                        hits = parsers.parse_hmmsearch_sto(
                            fp.read(),
                            input_sequence,
                        )
                    all_hits[f] = hits

        return all_hits

    def _get_msas(self,
        alignment_dir: str,
        input_sequence: Optional[str] = None,
        alignment_index: Optional[Any] = None,
    ):
        msa_data = self._parse_msa_data(alignment_dir, alignment_index)
        if(len(msa_data) == 0):
            if(input_sequence is None):
                raise ValueError(
                    """
                    If the alignment dir contains no MSAs, an input sequence 
                    must be provided.
                    """
                )

            msa_data["dummy"] = make_dummy_msa_obj(input_sequence)

        return list(msa_data.values())

    def _process_msa_feats(
        self,
        alignment_dir: str,
        input_sequence: Optional[str] = None,
        alignment_index: Optional[Any] = None
    ) -> Mapping[str, Any]:

        msas = self._get_msas(
            alignment_dir, input_sequence, alignment_index
        )
        msa_features = make_msa_features(
            msas=msas
        )

        return msa_features

    # Load and process sequence embedding features
    def _process_seqemb_features(self,
        alignment_dir: str,
    ) -> Mapping[str, Any]:
        seqemb_features = {}
        for f in os.listdir(alignment_dir):
            path = os.path.join(alignment_dir, f)
            ext = os.path.splitext(f)[-1]

            if (ext == ".pt"):
                # Load embedding file
                seqemb_data = torch.load(path)
                seqemb_features["seq_embedding"] = seqemb_data["representations"][33]

        return seqemb_features

    def process_fasta(
        self,
        fasta_path: str,
        alignment_dir: str,
        alignment_index: Optional[Any] = None,
        seqemb_mode: bool = False,
    ) -> FeatureDict:
        """Read a single FASTA record and its precomputed alignment features.

        Args:
            fasta_path (str): Path to the query FASTA.
            alignment_dir (str): Directory containing the alignment inputs.
            alignment_index (Mapping, optional): Packed alignment database
                index. The default (None) reads individual files.
            seqemb_mode (bool): Use a query-only MSA and load sequence
                embeddings. Defaults to False for the full-MSA input path.

        Returns:
            dict: Raw features including the encoded query sequence, residue
            indices [L], integer MSA [N, L] and deletion matrix [N, L], for
            L query residues and N distinct aligned sequences.

        Raises:
            ValueError: The FASTA does not contain exactly one record.
            FileNotFoundError: The FASTA or a requested alignment file is missing.
        """
        with open(fasta_path) as f:
            fasta_str = f.read()
        input_seqs, input_descs = parsers.parse_fasta(fasta_str)
        if len(input_seqs) != 1:
            raise ValueError(
                f"More than one input sequence found in {fasta_path}."
            )
        input_sequence = input_seqs[0]
        input_description = input_descs[0]
        num_res = len(input_sequence)

        hits = self._parse_template_hit_files(
            alignment_dir=alignment_dir,
            input_sequence=input_sequence,
            alignment_index=alignment_index,
        )

        template_features = make_template_features(
            input_sequence,
            hits,
            self.template_featurizer,
        )

        sequence_features = make_sequence_features(
            sequence=input_sequence,
            description=input_description,
            num_res=num_res,
        )

        sequence_embedding_features = {}
        # If using seqemb mode, generate a dummy MSA features using just the sequence
        if seqemb_mode:
            msa_features = make_dummy_msa_feats(input_sequence)
            sequence_embedding_features = self._process_seqemb_features(alignment_dir)
        else:
            msa_features = self._process_msa_feats(alignment_dir, input_sequence, alignment_index)
        
        return {
            **sequence_features,
            **msa_features, 
            **template_features,
            **sequence_embedding_features
        }
