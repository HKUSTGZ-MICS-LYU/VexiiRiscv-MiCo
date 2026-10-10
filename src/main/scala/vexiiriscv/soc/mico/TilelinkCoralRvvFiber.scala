package vexiiriscv.soc.mico

import spinal.core._
import spinal.core.fiber._
import spinal.lib._
import spinal.lib.bus.misc.SizeMapping
import spinal.lib.bus.tilelink
import spinal.lib.bus.tilelink.fabric._
import vexiiriscv.execute.coral._

/** Ordered, non-caching vector memory master with tagged outstanding requests.
  * Normally this port and the CPU coherent L1 share a coherent home (MiCo's L2).
  * The explicit software-maintenance mode instead uses non-coherent L1: software
  * must write back inputs, isolate and invalidate vector-written outputs, and
  * wait for completion. This Get/Put adapter does not provide those operations.
  */
class TilelinkCoralRvvFiber extends Area {
  val bus = Node.down()
  val logic = Fiber build new Area {
    bus.m2s forceParameters tilelink.M2sParameters(
      addressWidth = 32, dataWidth = CoralRvvMemory.wordBytes * 8,
      masters = List(tilelink.M2sAgent(name = TilelinkCoralRvvFiber.this,
        mapping = List(tilelink.M2sSource(id = SizeMapping(0, CoralRvvMemory.maxOutstanding),
          // The engine always moves exactly one bus word per request and expresses
          // sub-word precision with the byte mask, so the only emitted size is
          // wordBytes. SizeRange takes byte counts, not log2 sizes.
          emits = tilelink.M2sTransfers(
            get = tilelink.SizeRange(CoralRvvMemory.wordBytes, CoralRvvMemory.wordBytes),
            putFull = tilelink.SizeRange(CoralRvvMemory.wordBytes, CoralRvvMemory.wordBytes)))))))
    bus.s2m.supported load tilelink.S2mSupport.none()
    val memory = CoralRvvMemoryBus()
    val tl = bus.bus
    tl.a.valid := memory.cmd.valid
    memory.cmd.ready := tl.a.ready
    tl.a.opcode := memory.cmd.write.mux(tilelink.Opcode.A.PUT_FULL_DATA, tilelink.Opcode.A.GET)
    tl.a.param := 0
    // The RVV engine pipelines up to maxOutstanding word requests, so each one
    // carries its own source id and responses are matched by echoed id.
    tl.a.source := memory.cmd.id.resized
    tl.a.address := memory.cmd.address
    tl.a.size := memory.cmd.size.resized
    tl.a.mask := memory.cmd.mask
    tl.a.data := memory.cmd.data
    tl.a.corrupt := False
    memory.rsp.valid := tl.d.valid
    memory.rsp.id := tl.d.source.resized
    memory.rsp.data := tl.d.data
    memory.rsp.error := tl.d.denied || tl.d.corrupt
    tl.d.ready := memory.rsp.ready
  }
}
