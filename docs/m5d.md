# Motion integration
Pass an existing M4 FeatureDataset and full M5C directory into MotionDataset.
Use ds.inputs(i) for conditioning. Training returns ((inputs, (speaker_xyz, mask)),
(targets, (listener_xyz, mask))). Each role has its own boolean mask.
Arrays are normalized ConvoFusion features, not world coordinates.
Use the complete unsplit loader for audit_motion. The Slurm entry point
targets this project snapshot and takes the successful M5C job ID.
Outputs are private JSON summaries. Integration success does not establish
hand conventions, endpoint accuracy, visual quality or FGD validity.
