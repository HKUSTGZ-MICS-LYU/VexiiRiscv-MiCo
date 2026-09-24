// The simulator compiles .svh files from Spinal blackboxes only when they are
// included by a source file. Keep Coral's shared declarations global for
// modules such as RvvFrontEnd that rely on source-list ordering.
`include "rvv_backend.svh"
