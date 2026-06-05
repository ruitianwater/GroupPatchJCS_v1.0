====================================================================================================================
Reconstruction tests

Run the following MATLAB file for testing 3D CS Wave with the proposed joint compression technique

Run_B0SENSE_recon.m

-Warning: This script was tested with a compute node with RAM 1T, for proof-of-concept CS recon.
-If your compute node does not support high RAM, you may have to optimize the CS implementation to be more memory efficient, or check the other examples first.

-In the current implementation, the entire composite readout encoding matrix is explicitly written, which is not memory efficient.
-Such readout encoding matrix can be stored as a much smaller matrix spanning only one readout wave modulation period, and reused during reconstruction.
-However, this script only serves as a basic demo. The joint compression technique should universally benefit different CS implementations.

- For this implementation, RF array compression does not work for CS recon, since the compressed encoding matrix still exceed the min. memory of our sever.
- The CS Wave recon with RF-only compression can be optimized, but the joint compression should be much more efficient.

====================================================================================================================
Please cite the paper:
R.Tian, K.Scheffler, "Group-Patch Joint Compression: Compressing Dynamic B0 and Static RF Spatial Modulations Across k-Space Subregion Groups for Highly Accelerated MRI," Magnetic Resonance in Medicine, (2026), https://doi.org/10.1002/mrm.70439.
====================================================================================================================
Modified from the experiment 2025-07-02, Figure 8 from the paper above.



