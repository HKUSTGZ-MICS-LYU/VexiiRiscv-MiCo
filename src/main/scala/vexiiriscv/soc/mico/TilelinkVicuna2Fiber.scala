package vexiiriscv.soc.mico

import spinal.core._
import spinal.core.fiber._
import spinal.lib._
import spinal.lib.bus.misc.SizeMapping
import spinal.lib.bus.tilelink
import spinal.lib.bus.tilelink.fabric._
import vexiiriscv.execute.cvxif.{Vicuna2ObiBridge, Vicuna2ObiBus}

/** One outstanding OBI transaction. Every granted read AND write gets one
  * response. OBI has no RREADY; capacity is reserved before GNT. Increasing
  * concurrency requires TL-source-indexed reordering, not an arrival FIFO.
  * Only complete words within explicitly allowed RAM windows reach TileLink.
  */
class TilelinkVicuna2Fiber(dataWidth: Int, ramWindows: Seq[(BigInt, BigInt)], val maxOutstanding: Int = 2) extends Area {
  require(Set(32, 64)(dataWidth))
  require(Set(1, 2)(maxOutstanding))
  val bus = Node.down()
  val logic = Fiber build new Area {
    private val bytes = dataWidth / 8
    bus.m2s forceParameters tilelink.M2sParameters(
      addressWidth = 32, dataWidth = dataWidth,
      masters = List(tilelink.M2sAgent(name = TilelinkVicuna2Fiber.this,
        mapping = List(tilelink.M2sSource(id = SizeMapping(0, maxOutstanding),
          emits = tilelink.M2sTransfers(
            get = tilelink.SizeRange(bytes, bytes),
            putFull = tilelink.SizeRange(bytes, bytes),
            putPartial = tilelink.SizeRange(bytes, bytes)))))))
    bus.s2m.supported load tilelink.S2mSupport.none()
    // Do not add slave(): this Area bundle connects two component boundaries.
    // The standalone bridge owns the actual slave OBI direction declaration.
    val obi = Vicuna2ObiBus(dataWidth)
    val tl = bus.bus
    val bridge = new Vicuna2ObiBridge(tl.p, ramWindows, maxOutstanding = maxOutstanding)
    bridge.io.obi <> obi
    bridge.io.tl <> tl
    val idle = bridge.io.idle
    val faultAddress = bridge.io.faultAddress
  }
}
