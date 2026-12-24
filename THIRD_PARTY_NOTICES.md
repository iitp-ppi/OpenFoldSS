# Third-party notices

The inference engine and native attention sources include OpenFold and AlphaFold code. Original copyright and license headers are retained. The upstream Apache License 2.0 is in [licenses/OpenFold-Apache-2.0.txt](licenses/OpenFold-Apache-2.0.txt). The native softmax sources acknowledge FastFold and the compatibility header acknowledges NVIDIA Apex.

In this distribution the native extension has a package-qualified import, the input pipeline accepts the recorded example alignment order, and the runner reads the bundled stereochemistry table by default. The runner and build configuration are adapted for installed use.

The bundled `finetuning_no_templ_2.pt` is an unmodified checkpoint from the OpenFold v. 06_22 parameter distribution. The original accompanying license is included. [OpenFold parameters](https://openfold.readthedocs.io/en/latest/OpenFold_Parameters.html) · [Attribution 4.0 International](licenses/OpenFold-parameters-CC-BY-4.0.txt)

The bundled `stereo_chemical_props.txt` is an unmodified copy of the research table. The upstream OpenFold installer points to OpenStructure revision `7102c63615b64735c4941278d92b554ec94415f8`. Confirm the table's applicable redistribution terms before public release. [OpenStructure source file](https://git.scicore.unibas.ch/schwede/openstructure/-/raw/7102c63615b64735c4941278d92b554ec94415f8/modules/mol/alg/src/stereo_chemical_props.txt)

The bundled 7w8e_A FASTA, precomputed alignments and restraint CSV are copies of the project inputs. Confirm their redistribution terms and the project license before publication.

The monomer pipeline retains the precomputed-alignment reader. The external database search runner and training utilities are omitted. Serialization of state dictionaries uses PyTorch's weights-only loader. The supplied profile optimization code retains the original gradient and selection logic.
