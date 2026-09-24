package vexiiriscv.execute

import spinal.core.Bool

/** Architectural vector-state changes, analogous to FpuDirtyService.
  * PrivilegedPlugin owns VS/SD; vector implementations never assign its state.
  */
trait VectorStateService {
  def vectorGotDirty(): Bool
}
