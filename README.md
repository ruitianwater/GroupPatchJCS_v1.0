This is a package of example codes for the group-patch joint compression paper, including a Pulseq sequence example (Wave-CAIPI) and offline MATLAB reconstruction, under BSD 3-Clause License. The data is available in zenodo: 10.5281/zenodo.20533698

We propose a group-patch joint compression technique to reduce the computational burden of MRI image reconstruction associated with rapid B0 modulations and readout oversampling. 
For instance, during the frequency-encoding phase of FLASH/GRE sequences, rapid B0 field modulation and readout oversampling can be enabled to collect more k-space information per unit time. 
Depending on the linearity of the rapid B0 field, this approach corresponds to bunched-phase encoding or Wave-CAIPI (linear), or FRONSAC/local B0 coil modulations (nonlinear). 
While combining readout oversampling with multiple RF receivers accelerates acquisition, it significantly slows down reconstruction—particularly for iterative compressed sensing (CS) and neural network-based approaches. 
To address this, our proposed method jointly compresses data encoded by both the RF receivers and the rapid B0 fields within small k-space patches. 
Because the rapid B0 modulation is periodic along the k-space readout, the small compression matrices required for a single modulation period only need to be calculated once. 
These matrices can then be efficiently reused to compress the entire k-space patch-by-patch across different compression groups. 
The joint compression substantially surpasses the conventional RF array compression method, when rapid B0 field modulation and readout-oversampling are used for highly-accelerated MRI sampling.

Please check the reconstruction codes with the joint compression technique. A Pulseq package is also included, which was used to generate Wave-CAIPI sequences that require the joint compression technique.

Please cite the following paper:
R.Tian, K.Scheffler, "Group-Patch Joint Compression: Compressing Dynamic B0 and Static RF Spatial Modulations Across k-Space Subregion Groups for Highly Accelerated MRI," Magnetic Resonance in Medicine, (2026), https://doi.org/10.1002/mrm.70439.

It was also published in the conference:
Tian R, Scheffler K. k-space subregion-wise joint compression: compressing dynamic B0 and static RF field modulations for accelerated MRI. Abstract #01000. Oral presentation. The annual meeting of ISMRM, Cape Town, South Africa, 2026.

For further questions, please contact Rui Tian, rui.tian@tuebingen.mpg.de/ruitianwater@outlook.com

This package also includes third-party components to support running the codes:
- Pulseq (directory: pulseq-master), with its own license.
