package vexiiriscv.execute.coral

import spinal.core.{AreaObject, MaskedLiteral}
import vexiiriscv.riscv.{IntRegFile, PC_READ, RD, RS1, RS2, Resource, SingleDecoding}

/** Enabled Coral RVV instruction set, as data.
  *
  * `integerDescriptions` is the complete set of vector integer instructions the
  * checked-in Coral backend decodes and executes, and `memoryDescriptions` is the
  * unit-stride 8/16/32-bit load/store set that `CoralRvvMemory` drives. The RTL
  * decode is the authority for every entry here: a (funct3, funct6) pair is only
  * emitted when `rvv_backend_decode_unit_ari.sv` has an arm for it in the EMUL
  * block, in the EEW block and in `check_special`, and when the optional
  * sub-opcode field selects a case that block implements. Sources:
  *   ext/coralnpu/hdl/verilog/rvv/design/rvv_backend_decode_unit_ari.sv
  *   ext/coralnpu/hdl/verilog/rvv/design/rvv_backend_decode_unit_lsu.sv
  *   ext/coralnpu/hdl/verilog/rvv/inc/rvv_backend.svh
  *
  * An encoding mask only pins the constant instruction bits. It cannot check the
  * active vill/SEW/LMUL/EMUL, register-group alignment and overlap, vstart, the
  * SEW of widening/narrowing forms, or CSR availability, so `CoralRvvBridge`
  * re-checks the per-description flags before a command reaches the native core.
  * This table is an allowlist for this integration; it is NOT a Zve32x
  * compliance claim. 64-bit elements, floating point (OPFVV/OPFVF), the
  * whole-register / strided / indexed / segmented / masked / fault-only-first
  * memory forms, and the widening/narrowing converts this RTL does not contain
  * are deliberately absent.
  *
  * Field convention (matches `CoralRvvBridge`'s index taps): the `vs1` operand is
  * instruction[24:20] and the `vs2` operand is instruction[19:15]. The RVV
  * specification calls the field at [24:20] "vs2" and the field at [19:15] "vs1";
  * every EMUL and overlap field below is stated by bit position, so
  * `vs1EmulHalves` / `destMustNotOverlapNarrowVs1` describe [24:20] (the primary
  * vector source, and the RS1/immediate slot of the .vx/.vi forms) while
  * `vs2EmulHalves` / `destMustNotOverlapVs2` describe [19:15].
  *
  * EMUL halves are relative to the architectural LMUL: 2 = LMUL, 4 = 2*LMUL
  * (widening destination), 1 = LMUL/2 (narrowing destination). Scalar, immediate
  * and sub-opcode fields carry 1: they are not vector register groups.
  */
object CoralRvvInstructions extends AreaObject {
  sealed abstract class ScalarOperands(val scalarRs1: Boolean,
                                       val scalarRs2: Boolean,
                                       val scalarRd: Boolean) {
    def resources: Seq[Resource] =
      (if (scalarRs1) List(IntRegFile -> RS1) else Nil) ++
      (if (scalarRs2) List(IntRegFile -> RS2) else Nil) ++
      (if (scalarRd) List(IntRegFile -> RD) else Nil)
  }
  case object NoScalar extends ScalarOperands(false, false, false)
  case object ReadRs1 extends ScalarOperands(true, false, false)
  /** Constant-stride memory forms read the base address from rs1 and the stride
    * from rs2; both are real register operands and must be scheduled.
    */
  case object ReadRs1Rs2 extends ScalarOperands(true, true, false)
  case object WriteRd extends ScalarOperands(false, false, true)
  case object ReadRs1WriteRd extends ScalarOperands(true, false, true)
  case object ReadRs1Rs2WriteRd extends ScalarOperands(true, true, true)

  /** What the native `rs` operand port must carry for this instruction. */
  sealed abstract class ScalarKind
  case object NoScalarOperand extends ScalarKind
  case object RegisterOperand extends ScalarKind
  case object ImmediateOperand extends ScalarKind

  /** EMUL of each accessed register group, in halves of the architectural LMUL:
    * 2 = LMUL, 4 = 2*LMUL (widening), 1 = LMUL/2 (narrowing).
    */
  final case class Description(
      name: String,
      encoding: String,
      scalar: ScalarOperands,
      scalarKind: ScalarKind = NoScalarOperand,
      vdEmulHalves: Int = 2,
      vs1EmulHalves: Int = 2,
      vs2EmulHalves: Int = 2,
      maskable: Boolean = true,
      requiresVstartZero: Boolean = false,
      forbidsMaskedV0Destination: Boolean = false,
      destMustNotOverlapNarrowVs1: Boolean = false,
      destMustNotOverlapVs2: Boolean = false,
      writesMask: Boolean = false,
      vdSingleRegister: Boolean = false,
      vs1SingleRegister: Boolean = false,
      vs2SingleRegister: Boolean = false) {
    private val pattern = encoding.filterNot(_ == '_')
    require(pattern.length == 32 && pattern.forall(c => c == '0' || c == '1' || c == '-'),
      s"Invalid RVV encoding: $name $encoding")
    val value: BigInt = BigInt(pattern.map(c => if (c == '1') '1' else '0'), 2)
    val mask: BigInt = BigInt(pattern.map(c => if (c == '-') '0' else '1'), 2)
    val key = new MaskedLiteral(value, mask, 32)
    // Coral's host command carries the originating PC for precise fault reporting.
    val microOp: SingleDecoding = SingleDecoding(key, scalar.resources :+ PC_READ)
    microOp.setName(name.replace('.', '_'))
    // Software/elaboration checks; these do not generate a parallel HW decoder.
    def matches(instruction: BigInt): Boolean = (instruction & mask) == value
    def overlaps(that: Description): Boolean = ((value ^ that.value) & mask & that.mask) == 0
  }

  // ---- RVV encoding helpers -------------------------------------------------
  // All RVV arithmetic opcodes share 1010111; the class is funct3. The layout is
  // funct6 | vm | vs1[24:20] | vs2[19:15] | funct3 | vd[11:7] | opcode.
  private val RVV_OPCODE = "1010111"
  private val OPIVV = "000"
  private val OPMVV = "010"
  private val OPIVI = "011"
  private val OPIVX = "100"
  private val OPMVX = "110"

  private def encoding(funct6: String, vm: Char, vs1: String, vs2: String,
                       funct3: String, vd: String = "-----"): String =
    s"${funct6}_${vm}_${vs1}_${vs2}_${funct3}_${vd}_${RVV_OPCODE}"

  private def ari(name: String, funct6: String, funct3: String,
                  vm: Char = '-', vs1: String = "-----", vs2: String = "-----",
                  scalar: ScalarOperands = NoScalar, scalarKind: ScalarKind = NoScalarOperand,
                  vdEmulHalves: Int = 2, vs1EmulHalves: Int = 2, vs2EmulHalves: Int = 2,
                  maskable: Boolean = true, requiresVstartZero: Boolean = false,
                  forbidsMaskedV0Destination: Boolean = false,
                  destMustNotOverlapNarrowVs1: Boolean = false,
                  destMustNotOverlapVs2: Boolean = false,
                  writesMask: Boolean = false,
                  vdSingleRegister: Boolean = false,
                  vs1SingleRegister: Boolean = false,
                  vs2SingleRegister: Boolean = false): Description =
    Description(name, encoding(funct6, vm, vs1, vs2, funct3), scalar,
      scalarKind = scalarKind, vdEmulHalves = vdEmulHalves, vs1EmulHalves = vs1EmulHalves,
      vs2EmulHalves = vs2EmulHalves, maskable = maskable, requiresVstartZero = requiresVstartZero,
      forbidsMaskedV0Destination = forbidsMaskedV0Destination,
      destMustNotOverlapNarrowVs1 = destMustNotOverlapNarrowVs1,
      destMustNotOverlapVs2 = destMustNotOverlapVs2, writesMask = writesMask,
      vdSingleRegister = vdSingleRegister, vs1SingleRegister = vs1SingleRegister, vs2SingleRegister = vs2SingleRegister)

  /** Per-class builder: the OPI/OPM operand class pins the funct3 field and the
    * scalar wiring of its .vv/.vx/.vi forms, so each table entry below only
    * states what is special about it instead of forwarding 15 parameters through
    * five wrapper functions. `vs2Emul = 0` takes the class default ([19:15] is
    * the scalar/immediate slot of the .vx/.vi forms, hence LMUL/2).
    */
  private class OperandClass(funct3: String, classScalar: ScalarOperands,
                             classScalarKind: ScalarKind, classVs2Emul: Int) {
    def apply(name: String, funct6: String, vm: Char = '-', vs1: String = "-----",
              vs2: String = "-----", vdEmul: Int = 2, vs1Emul: Int = 2, vs2Emul: Int = 0,
              maskable: Boolean = true, vstartZero: Boolean = false,
              forbidV0: Boolean = true, narrowVs1: Boolean = false,
              overlapVs2: Boolean = false, writesMask: Boolean = false,
              vdSingleRegister: Boolean = false, vs1SingleRegister: Boolean = false,
              vs2SingleRegister: Boolean = false): Description =
      ari(name, funct6, funct3, vm = vm, vs1 = vs1, vs2 = vs2,
        scalar = classScalar, scalarKind = classScalarKind,
        vdEmulHalves = vdEmul, vs1EmulHalves = vs1Emul,
        vs2EmulHalves = if (vs2Emul == 0) classVs2Emul else vs2Emul,
        maskable = maskable, requiresVstartZero = vstartZero,
        forbidsMaskedV0Destination = forbidV0, destMustNotOverlapNarrowVs1 = narrowVs1,
        destMustNotOverlapVs2 = overlapVs2, writesMask = writesMask,
        vdSingleRegister = vdSingleRegister, vs1SingleRegister = vs1SingleRegister,
        vs2SingleRegister = vs2SingleRegister)
  }
  private val opiVv = new OperandClass(OPIVV, NoScalar, NoScalarOperand, 2)
  private val opiVx = new OperandClass(OPIVX, ReadRs1, RegisterOperand, 1)
  private val opiVi = new OperandClass(OPIVI, NoScalar, ImmediateOperand, 1)
  private val opmVv = new OperandClass(OPMVV, NoScalar, NoScalarOperand, 2)
  private val opmVx = new OperandClass(OPMVX, ReadRs1, RegisterOperand, 1)

  // ---- Configuration (OPCFG, handled by the native front end) ---------------
  // All three forms are disjoint. vsetivli's AVL is the immediate at [19:15];
  // vsetvl really reads scalar rs2. Do not use IntRegFile.TypeR on OP-V. They
  // are grouped here (not by a description flag) as `configDescriptions`, which
  // is the bridge's configuration path.
  private val setVli = Description("vsetvli", "0-----------_-----_111_-----_1010111",
    ReadRs1WriteRd, scalarKind = RegisterOperand)
  private val setIvli = Description("vsetivli", "11----------_-----_111_-----_1010111",
    WriteRd, scalarKind = ImmediateOperand)
  private val setVl = Description("vsetvl", "1000000_-----_-----_111_-----_1010111",
    ReadRs1Rs2WriteRd, scalarKind = RegisterOperand)
  /** The bridge's configuration path and the spec's vset-form checks use exactly
    * these three entries; grouping here is the single source of truth.
    */
  val configDescriptions: Seq[Description] = Seq(setVli, setIvli, setVl)

  // ---- OPIVV ----------------------------------------------------------------
  // .vv forms: both [24:20] and [19:15] are vector sources of the same EMUL.
  private val opivvSimple = Seq(
    "000000" -> "vadd.vv",
    "001001" -> "vand.vv",
    "001010" -> "vor.vv",
    "001011" -> "vxor.vv",
    "100101" -> "vsll.vv",
    "101000" -> "vsrl.vv",
    "101001" -> "vsra.vv",
    "100000" -> "vsaddu.vv",
    "100001" -> "vsadd.vv",
    "101010" -> "vssrl.vv",
    "101011" -> "vssra.vv"
  ).map { case (funct6, name) => opiVv(name, funct6) }

  private val opivvMinMax = Seq(
    "000010" -> "vsub.vv",
    "000100" -> "vminu.vv",
    "000101" -> "vmin.vv",
    "000110" -> "vmaxu.vv",
    "000111" -> "vmax.vv",
    "100010" -> "vssubu.vv",
    "100011" -> "vssub.vv"
  ).map { case (funct6, name) => opiVv(name, funct6) }

  private val opivvSpecial = Seq(
    opiVv("vsmul.vv", "100111"),
    // vrgather/vrgatherei16 may not be restarted, so vstart must be zero; vd may
    // not overlap either source group.
    opiVv("vrgather.vv", "001100", narrowVs1 = true, overlapVs2 = true, vstartZero = true),
    // OPIVV 001110 is vrgatherei16.vv (vslideup is OPIVX/OPIVI only).
    opiVv("vrgatherei16.vv", "001110", narrowVs1 = true, overlapVs2 = true, vstartZero = true),
    // vadc/vsbc use v0 as carry/borrow input: only vm=0 exists and vd cannot be v0.
    opiVv("vadc.vvm", "010000", vm = '0'),
    // vmadc/vmsbc reuse vm as the carry selector: vm=0 is the .vvm carry form,
    // vm=1 the plain .vv form. vd is a mask register, never a scalar rd.
    opiVv("vmadc.vvm", "010001", vm = '0', vdEmul = 1, narrowVs1 = true, overlapVs2 = true,
      writesMask = true),
    opiVv("vmadc.vv", "010001", vm = '1', vdEmul = 1, narrowVs1 = true, overlapVs2 = true,
      writesMask = true, maskable = false),
    opiVv("vsbc.vvm", "010010", vm = '0'),
    opiVv("vmsbc.vvm", "010011", vm = '0', vdEmul = 1, narrowVs1 = true, overlapVs2 = true,
      writesMask = true),
    opiVv("vmsbc.vv", "010011", vm = '1', vdEmul = 1, narrowVs1 = true, overlapVs2 = true,
      writesMask = true, maskable = false),
    // vmerge is vm=0 (v0 is the mask); vm=1 with [24:20]=0 is vmv.v.v.
    opiVv("vmerge.vvm", "010111", vm = '0'),
    opiVv("vmv.v.v", "010111", vm = '1', vs1 = "00000", vs1Emul = 1, vs2Emul = 2,
      maskable = false, forbidV0 = false),
    // Narrowing: architectural LMUL describes the narrow destination; the raw
    // [24:20] wide source is 2*LMUL and [19:15] is an LMUL shift vector.
    opiVv("vnsrl.wv", "101100", vdEmul = 2, vs1Emul = 4, vs2Emul = 2, narrowVs1 = true),
    opiVv("vnsra.wv", "101101", vdEmul = 2, vs1Emul = 4, vs2Emul = 2, narrowVs1 = true),
    opiVv("vnclipu.wv", "101110", vdEmul = 2, vs1Emul = 4, vs2Emul = 2, narrowVs1 = true),
    opiVv("vnclip.wv", "101111", vdEmul = 2, vs1Emul = 4, vs2Emul = 2, narrowVs1 = true),
    // Widening reductions write one destination register and read a one-register
    // seed at raw [19:15]; raw [24:20] follows LMUL.
    opiVv("vwredsumu.vs", "110000", vstartZero = true,
      vdSingleRegister = true, vs2SingleRegister = true),
    opiVv("vwredsum.vs", "110001", vstartZero = true,
      vdSingleRegister = true, vs2SingleRegister = true)
  )

  // Comparisons write a mask register, so vd is one register and never a scalar
  // rd; the destination group may not overlap either source.
  private val opivvCompare = Seq(
    "011000" -> "vmseq.vv",
    "011001" -> "vmsne.vv",
    "011010" -> "vmsltu.vv",
    "011011" -> "vmslt.vv",
    "011100" -> "vmsleu.vv",
    "011101" -> "vmsle.vv"
  ).map { case (funct6, name) =>
    opiVv(name, funct6, vdEmul = 1, narrowVs1 = true, overlapVs2 = true, writesMask = true)
  }

  private val opivvDescriptions: Seq[Description] =
    opivvSimple ++ opivvMinMax ++ opivvSpecial ++ opivvCompare

  // ---- OPIVX ----------------------------------------------------------------
  // .vx forms read scalar rs1 from [19:15]; [24:20] stays the vector source.
  private val opivxSimple = Seq(
    "000000" -> "vadd.vx",
    "000010" -> "vsub.vx",
    "000011" -> "vrsub.vx",
    "000100" -> "vminu.vx",
    "000101" -> "vmin.vx",
    "000110" -> "vmaxu.vx",
    "000111" -> "vmax.vx",
    "001001" -> "vand.vx",
    "001010" -> "vor.vx",
    "001011" -> "vxor.vx",
    "100101" -> "vsll.vx",
    "101000" -> "vsrl.vx",
    "101001" -> "vsra.vx",
    "100000" -> "vsaddu.vx",
    "100001" -> "vsadd.vx",
    "100010" -> "vssubu.vx",
    "100011" -> "vssub.vx",
    "101010" -> "vssrl.vx",
    "101011" -> "vssra.vx",
    "100111" -> "vsmul.vx",
    // vslidedown.vx has no destination/source overlap constraint beyond masking.
    "001111" -> "vslidedown.vx"
  ).map { case (funct6, name) => opiVx(name, funct6) }

  private val opivxSpecial = Seq(
    opiVx("vrgather.vx", "001100", narrowVs1 = true, vstartZero = true),
    opiVx("vslideup.vx", "001110", narrowVs1 = true),
    opiVx("vadc.vxm", "010000", vm = '0'),
    opiVx("vmadc.vxm", "010001", vm = '0', vdEmul = 1, narrowVs1 = true, writesMask = true),
    opiVx("vmadc.vx", "010001", vm = '1', vdEmul = 1, narrowVs1 = true, writesMask = true,
      maskable = false),
    opiVx("vsbc.vxm", "010010", vm = '0'),
    opiVx("vmsbc.vxm", "010011", vm = '0', vdEmul = 1, narrowVs1 = true, writesMask = true),
    opiVx("vmsbc.vx", "010011", vm = '1', vdEmul = 1, narrowVs1 = true, writesMask = true,
      maskable = false),
    opiVx("vmerge.vxm", "010111", vm = '0'),
    opiVx("vmv.v.x", "010111", vm = '1', vs1 = "00000", vs1Emul = 1, vs2Emul = 1,
      maskable = false, forbidV0 = false),
    opiVx("vnsrl.wx", "101100", vdEmul = 2, vs1Emul = 4, vs2Emul = 1, narrowVs1 = true),
    opiVx("vnsra.wx", "101101", vdEmul = 2, vs1Emul = 4, vs2Emul = 1, narrowVs1 = true),
    opiVx("vnclipu.wx", "101110", vdEmul = 2, vs1Emul = 4, vs2Emul = 1, narrowVs1 = true),
    opiVx("vnclip.wx", "101111", vdEmul = 2, vs1Emul = 4, vs2Emul = 1, narrowVs1 = true)
  )

  private val opivxCompare = Seq(
    "011000" -> "vmseq.vx",
    "011001" -> "vmsne.vx",
    "011010" -> "vmsltu.vx",
    "011011" -> "vmslt.vx",
    "011100" -> "vmsleu.vx",
    "011101" -> "vmsle.vx",
    "011110" -> "vmsgtu.vx",
    "011111" -> "vmsgt.vx"
  ).map { case (funct6, name) =>
    opiVx(name, funct6, vdEmul = 1, narrowVs1 = true, writesMask = true)
  }

  private val opivxDescriptions: Seq[Description] = opivxSimple ++ opivxSpecial ++ opivxCompare

  // ---- OPIVI ----------------------------------------------------------------
  // .vi forms carry the sign-extended imm[4:0] at [19:15]; there is no integer
  // register dependency, so scalar is NoScalar and scalarKind is ImmediateOperand.
  private val opiviSimple = Seq(
    "000000" -> "vadd.vi",
    "000011" -> "vrsub.vi",
    "001001" -> "vand.vi",
    "001010" -> "vor.vi",
    "001011" -> "vxor.vi",
    "100101" -> "vsll.vi",
    "101000" -> "vsrl.vi",
    "101001" -> "vsra.vi",
    "100000" -> "vsaddu.vi",
    "100001" -> "vsadd.vi",
    "101010" -> "vssrl.vi",
    "101011" -> "vssra.vi",
    "001111" -> "vslidedown.vi"
  ).map { case (funct6, name) => opiVi(name, funct6) }

  private val opiviSpecial = Seq(
    opiVi("vrgather.vi", "001100", narrowVs1 = true, vstartZero = true),
    opiVi("vslideup.vi", "001110", narrowVs1 = true),
    opiVi("vadc.vim", "010000", vm = '0'),
    opiVi("vmadc.vim", "010001", vm = '0', vdEmul = 1, narrowVs1 = true, writesMask = true),
    opiVi("vmadc.vi", "010001", vm = '1', vdEmul = 1, narrowVs1 = true, writesMask = true,
      maskable = false),
    opiVi("vmerge.vim", "010111", vm = '0'),
    opiVi("vmv.v.i", "010111", vm = '1', vs1 = "00000", vs1Emul = 1, vs2Emul = 1,
      maskable = false, forbidV0 = false),
    opiVi("vnsrl.wi", "101100", vdEmul = 2, vs1Emul = 4, vs2Emul = 1, narrowVs1 = true),
    opiVi("vnsra.wi", "101101", vdEmul = 2, vs1Emul = 4, vs2Emul = 1, narrowVs1 = true),
    opiVi("vnclipu.wi", "101110", vdEmul = 2, vs1Emul = 4, vs2Emul = 1, narrowVs1 = true),
    opiVi("vnclip.wi", "101111", vdEmul = 2, vs1Emul = 4, vs2Emul = 1, narrowVs1 = true),
    // vmv<nr>r.v: vm=1, [19:15] holds {00, nr} with nr in {1,2,4,8}. The group is
    // the absolute nr, which the LMUL-relative EMUL field cannot express and whose
    // natural encoding (2*nr) would not fit CoralRvvBridge's 3-bit EMUL taps, so
    // these entries carry the architectural LMUL and the nr group size is only
    // pinned by the exact [19:15] sub-opcode.
    ari("vmv1r.v", "100111", OPIVI, vm = '1', vs2 = "00000", vdEmulHalves = 2,
      vs1EmulHalves = 2, vs2EmulHalves = 1, maskable = false, forbidsMaskedV0Destination = false),
    ari("vmv2r.v", "100111", OPIVI, vm = '1', vs2 = "00001", vdEmulHalves = 2,
      vs1EmulHalves = 2, vs2EmulHalves = 1, maskable = false, forbidsMaskedV0Destination = false),
    ari("vmv4r.v", "100111", OPIVI, vm = '1', vs2 = "00011", vdEmulHalves = 2,
      vs1EmulHalves = 2, vs2EmulHalves = 1, maskable = false, forbidsMaskedV0Destination = false),
    ari("vmv8r.v", "100111", OPIVI, vm = '1', vs2 = "00111", vdEmulHalves = 2,
      vs1EmulHalves = 2, vs2EmulHalves = 1, maskable = false, forbidsMaskedV0Destination = false)
  )

  private val opiviCompare = Seq(
    "011000" -> "vmseq.vi",
    "011001" -> "vmsne.vi",
    "011100" -> "vmsleu.vi",
    "011101" -> "vmsle.vi",
    "011110" -> "vmsgtu.vi",
    "011111" -> "vmsgt.vi"
  ).map { case (funct6, name) =>
    opiVi(name, funct6, vdEmul = 1, narrowVs1 = true, writesMask = true)
  }

  private val opiviDescriptions: Seq[Description] =
    opiviSimple ++ opiviSpecial ++ opiviCompare

  // ---- OPMVV ----------------------------------------------------------------
  // Reductions write one destination register, read a one-register seed from
  // raw [19:15], and consume the full LMUL source group at raw [24:20].
  // Internal vs2 names [19:15]; do not swap it with the ISA's vs2 field.
  private val opmvvReductions = Seq(
    "000000" -> "vredsum.vs",
    "000001" -> "vredand.vs",
    "000010" -> "vredor.vs",
    "000011" -> "vredxor.vs",
    "000100" -> "vredminu.vs",
    "000101" -> "vredmin.vs",
    "000110" -> "vredmaxu.vs",
    "000111" -> "vredmax.vs"
  ).map { case (funct6, name) =>
    opmVv(name, funct6, vstartZero = true,
      vdSingleRegister = true, vs2SingleRegister = true)
  }

  private val opmvvAverage = Seq(
    "001000" -> "vaaddu.vv",
    "001001" -> "vaadd.vv",
    "001010" -> "vasubu.vv",
    "001011" -> "vasub.vv",
    "100000" -> "vdivu.vv",
    "100001" -> "vdiv.vv",
    "100010" -> "vremu.vv",
    "100011" -> "vrem.vv",
    "100100" -> "vmulhu.vv",
    "100101" -> "vmul.vv",
    "100110" -> "vmulhsu.vv",
    "100111" -> "vmulh.vv",
    "101001" -> "vmadd.vv",
    "101011" -> "vnmsub.vv",
    "101101" -> "vmacc.vv",
    "101111" -> "vnmsac.vv"
  ).map { case (funct6, name) => opmVv(name, funct6) }

  // Widening with 2*SEW destinations: no LMUL8 arm exists in the RTL, and the
  // bridge's >8 register check rejects it through vdEmulHalves = 4.
  private val opmvvWidening = Seq(
    "110000" -> "vwaddu.vv",
    "110001" -> "vwadd.vv",
    "110010" -> "vwsubu.vv",
    "110011" -> "vwsub.vv",
    "111000" -> "vwmulu.vv",
    "111010" -> "vwmulsu.vv",
    "111011" -> "vwmul.vv",
    "111100" -> "vwmaccu.vv",
    "111101" -> "vwmacc.vv",
    "111111" -> "vwmaccsu.vv"
  ).map { case (funct6, name) =>
    opmVv(name, funct6, vdEmul = 4, vs1Emul = 2, vs2Emul = 2, narrowVs1 = true, overlapVs2 = true)
  }

  // 2SEW = 2SEW op SEW: only the narrow [19:15] source overlaps vd.
  private val opmvvWideningW = Seq(
    "110100" -> "vwaddu.wv",
    "110101" -> "vwadd.wv",
    "110110" -> "vwsubu.wv",
    "110111" -> "vwsub.wv"
  ).map { case (funct6, name) =>
    opmVv(name, funct6, vdEmul = 4, vs1Emul = 4, vs2Emul = 2, overlapVs2 = true)
  }

  // Mask logic operates on EEW=1 mask registers, so each group is a single
  // register. EMUL halves 1 is the closest representable value (the bridge
  // over-approximates above m2) and vm must be 1.
  private val opmvvMaskLogic = Seq(
    "011000" -> "vmandn.mm",
    "011001" -> "vmand.mm",
    "011010" -> "vmor.mm",
    "011011" -> "vmxor.mm",
    "011100" -> "vmorn.mm",
    "011101" -> "vmnand.mm",
    "011110" -> "vmnor.mm",
    "011111" -> "vmxnor.mm"
  ).map { case (funct6, name) =>
    opmVv(name, funct6, vm = '1', vdEmul = 1, vs1Emul = 1, vs2Emul = 1, maskable = false,
      forbidV0 = false, writesMask = true)
  }

  private val opmvvUnary = Seq(
    // VWXUNARY0: sub-opcode at [19:15], source vector at [24:20].
    ari("vmv.x.s", "010000", OPMVV, vm = '1', vs2 = "00000", scalar = WriteRd,
      scalarKind = RegisterOperand, vdEmulHalves = 1, vs1EmulHalves = 1, vs2EmulHalves = 1,
      maskable = false, vs1SingleRegister = true),
    ari("vcpop.m", "010000", OPMVV, vs2 = "10000", scalar = WriteRd,
      scalarKind = RegisterOperand, vdEmulHalves = 1, vs1EmulHalves = 1, vs2EmulHalves = 1,
      requiresVstartZero = true, vs1SingleRegister = true),
    ari("vfirst.m", "010000", OPMVV, vs2 = "10001", scalar = WriteRd,
      scalarKind = RegisterOperand, vdEmulHalves = 1, vs1EmulHalves = 1, vs2EmulHalves = 1,
      requiresVstartZero = true, vs1SingleRegister = true),
    // VXUNARY0: same-width destination, narrower [24:20] source that may not
    // overlap vd. vf2 halves the source, vf4 quarters it (clamped to LMUL/2 here).
    ari("vzext.vf2", "010010", OPMVV, vs2 = "00110", vdEmulHalves = 2, vs1EmulHalves = 1,
      vs2EmulHalves = 1, forbidsMaskedV0Destination = true, destMustNotOverlapNarrowVs1 = true),
    ari("vsext.vf2", "010010", OPMVV, vs2 = "00111", vdEmulHalves = 2, vs1EmulHalves = 1,
      vs2EmulHalves = 1, forbidsMaskedV0Destination = true, destMustNotOverlapNarrowVs1 = true),
    ari("vzext.vf4", "010010", OPMVV, vs2 = "00100", vdEmulHalves = 2, vs1EmulHalves = 1,
      vs2EmulHalves = 1, forbidsMaskedV0Destination = true, destMustNotOverlapNarrowVs1 = true),
    ari("vsext.vf4", "010010", OPMVV, vs2 = "00101", vdEmulHalves = 2, vs1EmulHalves = 1,
      vs2EmulHalves = 1, forbidsMaskedV0Destination = true, destMustNotOverlapNarrowVs1 = true),
    // VMUNARY0: mask-producing forms write a mask register; viota/vid write a
    // vector. vid is restartable, so it does not require vstart == 0.
    ari("vmsbf.m", "010100", OPMVV, vs2 = "00001", vdEmulHalves = 1, vs1EmulHalves = 1,
      vs2EmulHalves = 1, requiresVstartZero = true, forbidsMaskedV0Destination = true,
      writesMask = true),
    ari("vmsof.m", "010100", OPMVV, vs2 = "00010", vdEmulHalves = 1, vs1EmulHalves = 1,
      vs2EmulHalves = 1, requiresVstartZero = true, forbidsMaskedV0Destination = true,
      writesMask = true),
    ari("vmsif.m", "010100", OPMVV, vs2 = "00011", vdEmulHalves = 1, vs1EmulHalves = 1,
      vs2EmulHalves = 1, requiresVstartZero = true, forbidsMaskedV0Destination = true,
      writesMask = true),
    ari("viota.m", "010100", OPMVV, vs2 = "10000", vdEmulHalves = 2, vs1EmulHalves = 1,
      vs2EmulHalves = 1, requiresVstartZero = true, forbidsMaskedV0Destination = true),
    ari("vid.v", "010100", OPMVV, vs1 = "00000", vs2 = "10001", vdEmulHalves = 2,
      vs1EmulHalves = 1, vs2EmulHalves = 1, forbidsMaskedV0Destination = true),
    // vcompress.vm is unmasked-only, may not be restarted, and vd may not overlap
    // either source group.
    opmVv("vcompress.vm", "010111", vm = '1', vdEmul = 2, vs1Emul = 2, vs2Emul = 1,
      maskable = false, forbidV0 = false, narrowVs1 = true, overlapVs2 = true,
      vstartZero = true)
  )

  private val opmvvDescriptions: Seq[Description] =
    opmvvReductions ++ opmvvAverage ++ opmvvWidening ++ opmvvWideningW ++ opmvvMaskLogic ++
      opmvvUnary

  // ---- OPMVX ----------------------------------------------------------------
  // .vx forms read scalar rs1 from [19:15]; [24:20] stays the vector source.
  private val opmvxSimple = Seq(
    "001000" -> "vaaddu.vx",
    "001001" -> "vaadd.vx",
    "001010" -> "vasubu.vx",
    "001011" -> "vasub.vx",
    "100000" -> "vdivu.vx",
    "100001" -> "vdiv.vx",
    "100010" -> "vremu.vx",
    "100011" -> "vrem.vx",
    "100100" -> "vmulhu.vx",
    "100101" -> "vmul.vx",
    "100110" -> "vmulhsu.vx",
    "100111" -> "vmulh.vx",
    "101001" -> "vmadd.vx",
    "101011" -> "vnmsub.vx",
    "101101" -> "vmacc.vx",
    "101111" -> "vnmsac.vx"
  ).map { case (funct6, name) => opmVx(name, funct6) }

  // Permutations: vd may not overlap the wide [24:20] source.
  private val opmvxSlides = Seq(
    "001110" -> "vslide1up.vx",
    "001111" -> "vslide1down.vx"
  ).map { case (funct6, name) => opmVx(name, funct6, narrowVs1 = true) }

  private val opmvxWidening = Seq(
    "110000" -> "vwaddu.vx",
    "110001" -> "vwadd.vx",
    "110010" -> "vwsubu.vx",
    "110011" -> "vwsub.vx",
    "111000" -> "vwmulu.vx",
    "111010" -> "vwmulsu.vx",
    "111011" -> "vwmul.vx",
    "111100" -> "vwmaccu.vx",
    "111101" -> "vwmacc.vx",
    "111111" -> "vwmaccsu.vx",
    // vwmaccus has no .vv form: the unsigned narrow source is scalar rs1.
    "111110" -> "vwmaccus.vx"
  ).map { case (funct6, name) =>
    opmVx(name, funct6, vdEmul = 4, vs1Emul = 2, vs2Emul = 1, narrowVs1 = true)
  }

  // 2SEW = 2SEW op SEW: the [19:15] operand is scalar, so only the destination
  // group is constrained by EMUL.
  private val opmvxWideningW = Seq(
    "110100" -> "vwaddu.wx",
    "110101" -> "vwadd.wx",
    "110110" -> "vwsubu.wx",
    "110111" -> "vwsub.wx"
  ).map { case (funct6, name) =>
    opmVx(name, funct6, vdEmul = 4, vs1Emul = 4, vs2Emul = 1)
  }

  private val opmvxUnary = Seq(
    // VMV.S.X is the only OPMVX VWXUNARY0 form: the sub-opcode is the whole
    // [24:20] field, which must be zero, and rs1 at [19:15] is the broadcast value.
    ari("vmv.s.x", "010000", OPMVX, vm = '1', vs1 = "00000", scalar = ReadRs1,
      scalarKind = RegisterOperand, vdEmulHalves = 1, vs1EmulHalves = 1, vs2EmulHalves = 1,
      maskable = false, vdSingleRegister = true)
  )
  // NOTE: there is deliberately no `vwcvt.x.x.v` / `vwcvtu.x.x.v` entry. They are not
  // separate encodings on this core: the toolchain emits them as the existing
  // widening .vx forms with rs1 = x0, which is exactly what they mean.
  //   vwcvt.x.x.v  v8,v2 = 0xc6206457 = vwadd.vx  v8,v2,x0
  //   vwcvtu.x.x.v v8,v2 = 0xc2206457 = vwaddu.vx v8,v2,x0
  // Adding them as their own descriptions is rejected at elaboration because the
  // masks collide with vwadd.vx/vwaddu.vx, and rightly so. `CoralRvvInstructionSetSim`
  // checks the assembler's real words by value instead.

  private val opmvxDescriptions: Seq[Description] =
    opmvxSimple ++ opmvxSlides ++ opmvxWidening ++ opmvxWideningW ++ opmvxUnary

  /** Every integer instruction the ARI decoder implements. */
  val integerDescriptions: Seq[Description] =
    opivvDescriptions ++ opivxDescriptions ++ opiviDescriptions ++
      opmvvDescriptions ++ opmvxDescriptions

  /** Memory forms described to Vexii: unit-stride (regular and segmented),
    * constant-stride, indexed (regular and segmented), whole-register and mask.
    * The bridge still keeps forms with unresolved native behavior illegal (plain
    * constant stride and indexed EEW != SEW); fault-only-first is absent because
    * the external LSU interface cannot report the fault element or update vl.
    */
  /** Common shape of every memory description: base address in scalar rs1, one
    * architectural destination group, single-register sources, never maskable.
    * `ReadRs1Rs2` adds the constant-stride rs2 operand.
    */
  private def memDesc(name: String, encoding: String,
                      scalar: ScalarOperands = ReadRs1): Description =
    Description(name, encoding, scalar, scalarKind = RegisterOperand,
      vdEmulHalves = 2, vs1EmulHalves = 1, vs2EmulHalves = 1, maskable = false)

  private val memoryField = Seq(8 -> "000", 16 -> "101", 32 -> "110")
  private val unitStrideMemory: Seq[Description] = for {
    store <- Seq(false, true)
    (width, funct3) <- memoryField
  } yield {
    // lumop is the constant 00000 at [24:20]; [19:15] is the scalar base address.
    memDesc(s"${if (store) "vse" else "vle"}$width.v",
      s"000000_1_00000_-----_${funct3}_-----_${if (store) "0100111" else "0000111"}")
  }

  // vlse<ew>.v / vsse<ew>.v: constant stride, mop=10, nf=0, EEW == SEW.
  //
  // Bits 24:20 are the STRIDE REGISTER for this form, not a lumop. The lumop field
  // only exists when mop=00 (unit-stride); mop=10 reuses the same bits for spec
  // rs2. Verified against the assembler, which is what actually produces our
  // kernels:
  //   vlse8.v v8,(a0),a1 = 0x0ab50407  [24:20]=0x0b (a1 = x11)
  //   vlse8.v v8,(a0),a2 = 0x0ac50407  [24:20]=0x0c (a2 = x12)
  //   vlse8.v v8,(a0),t0 = 0x0a550407  [24:20]=0x05 (t0 = x5)
  // Pinning 24:20 to 00000 here made the description match no real encoding at
  // all, which surfaced as an illegal-instruction trap on the CPU rather than as a
  // decode error. The field is therefore a don't-care and the stride arrives on
  // the rs2 register operand.
  private val stridedMemory: Seq[Description] = for {
    store <- Seq(false, true)
    (width, funct3) <- memoryField
  } yield {
    // rs2 is the byte stride, so it must be read as a register operand. Vexii maps
    // RS2 to instruction bits 24:20, which is exactly the field above.
    memDesc(s"${if (store) "vsse" else "vlse"}$width.v",
      s"000010_1_-----_-----_${funct3}_-----_${if (store) "0100111" else "0000111"}",
      scalar = ReadRs1Rs2)
  }

  // vlseg<nf>e<ew>.v / vsseg<nf>e<ew>.v: the unit-stride segmented form. The
  // encoded nf field is (field count - 1), and Coral's LSU has EMUL tables for
  // every count 1 through 8, not only powers of two. nf=1 is the plain access
  // already listed above; lumop remains 00000.
  private val segmentFields = (2 to 8).map(count =>
    String.format("%3s", Integer.toBinaryString(count - 1)).replace(' ', '0') -> count)
  private val segmentedMemory: Seq[Description] = for {
    store <- Seq(false, true)
    (nf, count) <- segmentFields
    (width, funct3) <- memoryField
  } yield memDesc(s"v${if (store) "s" else "l"}seg${count}e$width.v",
    s"${nf}000_1_00000_-----_${funct3}_-----_${if (store) "0100111" else "0000111"}")

  // Indexed regular and segmented forms. mop is 01 (unordered) or 11 (ordered),
  // and encoded nf is (field count - 1). The index vector is the 24:20 field and
  // the scalar base is 19:15, so both are don't-care in the pattern (the base
  // comes from the host scalar port and the index register is the core's vs2).
  private val indexedMemory: Seq[Description] = for {
    store <- Seq(false, true)
    ordered <- Seq(false, true)
    (nf, count) <- (Seq("000" -> 1) ++ segmentFields)
    (width, funct3) <- memoryField
  } yield memDesc(
    if (count == 1)
      s"v${if (store) "s" else "l"}${if (ordered) "o" else "u"}xei$width.v"
    else
      s"v${if (store) "s" else "l"}${if (ordered) "o" else "u"}xseg${count}ei$width.v",
    s"${nf}0${if (ordered) "11" else "01"}_1_-----_-----_${funct3}_-----_" +
      s"${if (store) "0100111" else "0000111"}")

  // vl<nf>re<eew>.v / vs<nf>r.v: the group is nf 128-bit registers regardless of
  // the vtype LMUL. nf is encoded in [31:29]; funct6 = nf | mew=0 | mop=00.
  private val wholeRegisterFields = Seq("000" -> "1", "001" -> "2", "011" -> "4", "111" -> "8")
  private val wholeRegisterLoads: Seq[Description] = for {
    (nf, count) <- wholeRegisterFields
    (width, funct3) <- memoryField
  } yield memDesc(s"vl${count}re$width.v",
    s"${nf}000_1_01000_-----_${funct3}_-----_0000111")
  // Whole-register stores are e8 only in this RTL.
  private val wholeRegisterStores: Seq[Description] = for ((nf, count) <- wholeRegisterFields)
    yield memDesc(s"vs${count}r.v", s"${nf}000_1_01000_-----_000_-----_0100111")

  // vlm.v / vsm.v move a mask register, i.e. ceil(vl / 8) bytes of one register.
  private val maskMemory: Seq[Description] = Seq(false, true).map { store =>
    memDesc(if (store) "vsm.v" else "vlm.v",
      s"000000_1_01011_-----_000_-----_${if (store) "0100111" else "0000111"}")
  }

  val memoryDescriptions: Seq[Description] =
    unitStrideMemory ++ segmentedMemory ++ stridedMemory ++ indexedMemory ++
      wholeRegisterLoads ++ wholeRegisterStores ++ maskMemory

  /** Everything the plugin can enable without the optional memory engine. */
  val supportedDescriptions: Seq[Description] = configDescriptions ++ integerDescriptions

  // Named accessors for the entries the bridge or the tests single out.
  private def named(n: String): Description =
    integerDescriptions.find(_.name == n).getOrElse(
      throw new NoSuchElementException(s"Missing RVV description: $n"))
  val VSETIVLI = setIvli.microOp
  val VSETVL = setVl.microOp
  val VMV_V_X = named("vmv.v.x").microOp
  val VADD_VV = named("vadd.vv").microOp
  val VMV_X_S = named("vmv.x.s").microOp

  /** Every description this object can ever enable, for elaboration-time checks. */
  private val enabledDescriptions: Seq[Description] =
    supportedDescriptions ++ memoryDescriptions

  // The table is only sound if every name is unique and no two masks can match the
  // same instruction word; a collision would silently shadow one entry.
  require(enabledDescriptions.map(_.name).distinct.size == enabledDescriptions.size,
    "Duplicate RVV description names")
  for (pair <- enabledDescriptions.combinations(2)) {
    require(!pair.head.overlaps(pair.last),
      s"Overlapping RVV masks: ${pair.head.name}, ${pair.last.name}")
  }

  // The maskable flag must agree with the pinned vm bit: vm=0 pinned means the
  // masked encoding is the only legal one, vm=1 pinned means the instruction is
  // unmasked-only (mask logic, vmv, vcompress, vmv<nr>r, the scalar-output unary
  // forms). Comparisons leave vm free: both the masked and the unmasked encoding
  // are legal, so their vm bit stays '-'.
  for (description <- enabledDescriptions if ((description.mask >> 25) & 1) == 1) {
    val vmValue = ((description.value >> 25) & 1) == 1
    if (vmValue) {
      require(!description.maskable,
        s"${description.name} pins vm=1 but is marked maskable")
    } else {
      require(description.maskable,
        s"${description.name} pins vm=0 but is not marked maskable")
    }
  }

  // CoralRvvBridge stores each EMUL in a 3-bit field; only 1/2/4 are meaningful.
  for (description <- enabledDescriptions) {
    for ((label, halves) <- Seq("vd" -> description.vdEmulHalves,
                                "vs1" -> description.vs1EmulHalves,
                                "vs2" -> description.vs2EmulHalves)) {
      require(halves >= 1 && halves <= 4,
        s"${description.name} $label EMUL halves out of range: $halves")
    }
  }
}
