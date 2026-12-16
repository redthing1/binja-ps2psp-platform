#include "data/mmio_tables.hpp"

#include <iterator>

using namespace BinaryNinja;

namespace ps2psp::data {

namespace {

// PS2 Emotion Engine hardware registers (Timers, IPU, GIF, VIF0/1, FIFOs, DMAC, INTC, SIF, GS Privileged)
constexpr MmioRegEntry kPs2EeMmio[] = {
    // EE Timers 0..3
    {0x10000000, "T0_COUNT", 4},
    {0x10000010, "T0_MODE", 4},
    {0x10000020, "T0_COMP", 4},
    {0x10000030, "T0_HOLD", 4},
    {0x10000800, "T1_COUNT", 4},
    {0x10000810, "T1_MODE", 4},
    {0x10000820, "T1_COMP", 4},
    {0x10000830, "T1_HOLD", 4},
    {0x10001000, "T2_COUNT", 4},
    {0x10001010, "T2_MODE", 4},
    {0x10001020, "T2_COMP", 4},
    {0x10001800, "T3_COUNT", 4},
    {0x10001810, "T3_MODE", 4},
    {0x10001820, "T3_COMP", 4},
    // IPU
    {0x10002000, "IPU_CMD", 8},
    {0x10002010, "IPU_CTRL", 4},
    {0x10002020, "IPU_BP", 4},
    {0x10002030, "IPU_TOP", 8},
    // GIF
    {0x10003000, "GIF_CTRL", 4},
    {0x10003010, "GIF_MODE", 4},
    {0x10003020, "GIF_STAT", 4},
    {0x10003040, "GIF_TAG0", 4},
    {0x10003050, "GIF_TAG1", 4},
    {0x10003060, "GIF_TAG2", 4},
    {0x10003070, "GIF_TAG3", 4},
    {0x10003080, "GIF_CNT", 4},
    {0x10003090, "GIF_P3CNT", 4},
    {0x100030A0, "GIF_P3TAG", 4},
    // VIF0
    {0x10003800, "VIF0_STAT", 4},
    {0x10003810, "VIF0_FBRST", 4},
    {0x10003820, "VIF0_ERR", 4},
    {0x10003830, "VIF0_MARK", 4},
    {0x10003840, "VIF0_CYCLE", 4},
    {0x10003850, "VIF0_MODE", 4},
    {0x10003860, "VIF0_NUM", 4},
    {0x10003870, "VIF0_MASK", 4},
    {0x10003880, "VIF0_CODE", 4},
    {0x10003890, "VIF0_ITOPS", 4},
    {0x100038D0, "VIF0_ITOP", 4},
    {0x10003900, "VIF0_R0", 4},
    {0x10003910, "VIF0_R1", 4},
    {0x10003920, "VIF0_R2", 4},
    {0x10003930, "VIF0_R3", 4},
    {0x10003940, "VIF0_C0", 4},
    {0x10003950, "VIF0_C1", 4},
    {0x10003960, "VIF0_C2", 4},
    {0x10003970, "VIF0_C3", 4},
    // VIF1
    {0x10003C00, "VIF1_STAT", 4},
    {0x10003C10, "VIF1_FBRST", 4},
    {0x10003C20, "VIF1_ERR", 4},
    {0x10003C30, "VIF1_MARK", 4},
    {0x10003C40, "VIF1_CYCLE", 4},
    {0x10003C50, "VIF1_MODE", 4},
    {0x10003C60, "VIF1_NUM", 4},
    {0x10003C70, "VIF1_MASK", 4},
    {0x10003C80, "VIF1_CODE", 4},
    {0x10003C90, "VIF1_ITOPS", 4},
    {0x10003CA0, "VIF1_BASE", 4},
    {0x10003CB0, "VIF1_OFST", 4},
    {0x10003CC0, "VIF1_TOPS", 4},
    {0x10003CD0, "VIF1_ITOP", 4},
    {0x10003CE0, "VIF1_TOP", 4},
    {0x10003D00, "VIF1_R0", 4},
    {0x10003D10, "VIF1_R1", 4},
    {0x10003D20, "VIF1_R2", 4},
    {0x10003D30, "VIF1_R3", 4},
    {0x10003D40, "VIF1_C0", 4},
    {0x10003D50, "VIF1_C1", 4},
    {0x10003D60, "VIF1_C2", 4},
    {0x10003D70, "VIF1_C3", 4},
    // FIFOs
    {0x10004000, "VIF0_FIFO", 16},
    {0x10005000, "VIF1_FIFO", 16},
    {0x10006000, "GIF_FIFO", 16},
    {0x10007000, "IPU_OUT_FIFO", 16},
    {0x10007010, "IPU_IN_FIFO", 16},
    // DMAC Channels 0..9
    {0x10008000, "D0_CHCR", 4},
    {0x10008010, "D0_MADR", 4},
    {0x10008020, "D0_QWC", 4},
    {0x10008030, "D0_TADR", 4},
    {0x10009000, "D1_CHCR", 4},
    {0x10009010, "D1_MADR", 4},
    {0x10009020, "D1_QWC", 4},
    {0x10009030, "D1_TADR", 4},
    {0x1000A000, "D2_CHCR", 4},
    {0x1000A010, "D2_MADR", 4},
    {0x1000A020, "D2_QWC", 4},
    {0x1000A030, "D2_TADR", 4},
    {0x1000B000, "D3_CHCR", 4},
    {0x1000B010, "D3_MADR", 4},
    {0x1000B020, "D3_QWC", 4},
    {0x1000B400, "D4_CHCR", 4},
    {0x1000B410, "D4_MADR", 4},
    {0x1000B420, "D4_QWC", 4},
    {0x1000B430, "D4_TADR", 4},
    {0x1000C000, "D5_CHCR", 4},
    {0x1000C010, "D5_MADR", 4},
    {0x1000C020, "D5_QWC", 4},
    {0x1000C400, "D6_CHCR", 4},
    {0x1000C410, "D6_MADR", 4},
    {0x1000C420, "D6_QWC", 4},
    {0x1000C430, "D6_TADR", 4},
    {0x1000C800, "D7_CHCR", 4},
    {0x1000C810, "D7_MADR", 4},
    {0x1000C820, "D7_QWC", 4},
    {0x1000D000, "D8_CHCR", 4},
    {0x1000D010, "D8_MADR", 4},
    {0x1000D020, "D8_QWC", 4},
    {0x1000D080, "D8_SADR", 4},
    {0x1000D400, "D9_CHCR", 4},
    {0x1000D410, "D9_MADR", 4},
    {0x1000D420, "D9_QWC", 4},
    {0x1000D430, "D9_TADR", 4},
    {0x1000D480, "D9_SADR", 4},
    // DMAC Control
    {0x1000E000, "D_CTRL", 4},
    {0x1000E010, "D_STAT", 4},
    {0x1000E020, "D_PCR", 4},
    {0x1000E030, "D_SQWC", 4},
    {0x1000E040, "D_RBSR", 4},
    {0x1000E050, "D_RBOR", 4},
    {0x1000E060, "D_STADR", 4},
    {0x1000F520, "D_ENABLER", 4},
    {0x1000F590, "D_ENABLEW", 4},
    // INTC & SIF
    {0x1000F000, "INTC_STAT", 4},
    {0x1000F010, "INTC_MASK", 4},
    {0x1000F200, "SIF_MSCOM", 4},
    {0x1000F210, "SIF_SMCOM", 4},
    {0x1000F220, "SIF_MSFLG", 4},
    {0x1000F230, "SIF_SMFLG", 4},
    {0x1000F240, "SIF_CTRL", 4},
    {0x1000F260, "SIF_BD6", 4},
    // GS Privileged Registers
    {0x12000000, "GS_PMODE", 8},
    {0x12000010, "GS_SMODE1", 8},
    {0x12000020, "GS_SMODE2", 8},
    {0x12000030, "GS_SRFSH", 8},
    {0x12000040, "GS_SYNCH1", 8},
    {0x12000050, "GS_SYNCH2", 8},
    {0x12000060, "GS_SYNCV", 8},
    {0x12000070, "GS_DISPFB1", 8},
    {0x12000080, "GS_DISPLAY1", 8},
    {0x12000090, "GS_DISPFB2", 8},
    {0x120000A0, "GS_DISPLAY2", 8},
    {0x120000B0, "GS_EXTBUF", 8},
    {0x120000C0, "GS_EXTDATA", 8},
    {0x120000D0, "GS_EXTWRITE", 8},
    {0x120000E0, "GS_BGCOLOR", 8},
    {0x12001000, "GS_CSR", 8},
    {0x12001010, "GS_IMR", 8},
    {0x12001040, "GS_BUSDIR", 8},
    {0x12001080, "GS_SIGLBLID", 8},
};

// PS2 IOP hardware registers (KSEG1 primary used by IRX drivers + KUSEG mirror + Cache Ctrl)
constexpr MmioRegEntry kPs2IopMmio[] = {
    // KSEG1 uncached MMIO (standard access window in IOP IRX modules)
    {0xBD000000, "IOP_SIF_MSCOM", 4},
    {0xBD000010, "IOP_SIF_SMCOM", 4},
    {0xBD000020, "IOP_SIF_MSFLG", 4},
    {0xBD000030, "IOP_SIF_SMFLG", 4},
    {0xBD000040, "IOP_SIF_CTRL", 4},
    {0xBF402004, "CDVD_N_CMD", 1},
    {0xBF402005, "CDVD_N_READY", 1},
    {0xBF402008, "CDVD_ISTAT", 1},
    {0xBF40200A, "CDVD_STATUS", 1},
    {0xBF402016, "CDVD_S_CMD", 1},
    {0xBF402017, "CDVD_S_STATUS", 1},
    {0xBF801070, "IOP_I_STAT", 4},
    {0xBF801074, "IOP_I_MASK", 4},
    {0xBF801078, "IOP_I_CTRL", 4},
    {0xBF8010F0, "IOP_DPCR", 4},
    {0xBF8010F4, "IOP_DICR", 4},
    {0xBF801450, "IOP_ICFG", 4},
    {0xBF801570, "IOP_DPCR2", 4},
    {0xBF801574, "IOP_DICR2", 4},
    {0xBF802070, "IOP_POST2", 4},
    {0xBF808200, "SIO2_SEND3", 4},
    {0xBF808240, "SIO2_SEND1", 4},
    {0xBF808260, "SIO2_FIFO_IN", 4},
    {0xBF808264, "SIO2_FIFO_OUT", 4},
    {0xBF808268, "SIO2_CTRL", 4},
    {0xBF80826C, "SIO2_RECV1", 4},
    {0xBF808270, "SIO2_RECV2", 4},
    {0xBF808274, "SIO2_RECV3", 4},
    {0xBF808280, "SIO2_INTR", 4},
    {0xBF90019A, "SPU2_CORE0_ATTR", 2},
    {0xBF900344, "SPU2_CORE0_STATX", 2},
    {0xBF90059A, "SPU2_CORE1_ATTR", 2},
    {0xBF900744, "SPU2_CORE1_STATX", 2},
    {0xBF9007C0, "SPU2_SPDIF_OUT", 2},
    {0xBF9007C2, "SPU2_SPDIF_IRQ", 2},
    // KUSEG physical MMIO mirror
    {0x1D000000, "IOP_SIF_MSCOM_PHYS", 4},
    {0x1D000010, "IOP_SIF_SMCOM_PHYS", 4},
    {0x1D000020, "IOP_SIF_MSFLG_PHYS", 4},
    {0x1D000030, "IOP_SIF_SMFLG_PHYS", 4},
    {0x1D000040, "IOP_SIF_CTRL_PHYS", 4},
    {0x1F402004, "CDVD_N_CMD_PHYS", 1},
    {0x1F402005, "CDVD_N_READY_PHYS", 1},
    {0x1F402008, "CDVD_ISTAT_PHYS", 1},
    {0x1F40200A, "CDVD_STATUS_PHYS", 1},
    {0x1F402016, "CDVD_S_CMD_PHYS", 1},
    {0x1F402017, "CDVD_S_STATUS_PHYS", 1},
    {0x1F801070, "IOP_I_STAT_PHYS", 4},
    {0x1F801074, "IOP_I_MASK_PHYS", 4},
    {0x1F801078, "IOP_I_CTRL_PHYS", 4},
    {0x1F8010F0, "IOP_DPCR_PHYS", 4},
    {0x1F8010F4, "IOP_DICR_PHYS", 4},
    {0x1F801450, "IOP_ICFG_PHYS", 4},
    {0x1F801570, "IOP_DPCR2_PHYS", 4},
    {0x1F801574, "IOP_DICR2_PHYS", 4},
    {0x1F802070, "IOP_POST2_PHYS", 4},
    {0x1F808200, "SIO2_SEND3_PHYS", 4},
    {0x1F808240, "SIO2_SEND1_PHYS", 4},
    {0x1F808260, "SIO2_FIFO_IN_PHYS", 4},
    {0x1F808264, "SIO2_FIFO_OUT_PHYS", 4},
    {0x1F808268, "SIO2_CTRL_PHYS", 4},
    {0x1F80826C, "SIO2_RECV1_PHYS", 4},
    {0x1F808270, "SIO2_RECV2_PHYS", 4},
    {0x1F808274, "SIO2_RECV3_PHYS", 4},
    {0x1F808280, "SIO2_INTR_PHYS", 4},
    {0x1F90019A, "SPU2_CORE0_ATTR_PHYS", 2},
    {0x1F900344, "SPU2_CORE0_STATX_PHYS", 2},
    {0x1F90059A, "SPU2_CORE1_ATTR_PHYS", 2},
    {0x1F900744, "SPU2_CORE1_STATX_PHYS", 2},
    {0x1F9007C0, "SPU2_SPDIF_OUT_PHYS", 2},
    {0x1F9007C2, "SPU2_SPDIF_IRQ_PHYS", 2},
    {0xFFFE0130, "IOP_CACHE_CTRL", 4},
};

// PSP Allegrex KSEG1 MMIO registers (verified against uOFW include/common/hardware.h & drivers)
constexpr MmioRegEntry kPspMmio[] = {
    {0xBC100000, "SYSREG_NMI_ENABLE", 4},
    {0xBC100004, "SYSREG_NMI_MASK", 4},
    {0xBC100040, "SYSREG_RAM_SIZE", 4},
    {0xBC10004C, "SYSREG_RESET_ENABLE", 4},
    {0xBC100050, "SYSREG_BUSCLK_ENABLE", 4},
    {0xBC100054, "SYSREG_CLK1_ENABLE", 4},
    {0xBC100058, "SYSREG_CLK2_ENABLE", 4},
    {0xBC10005C, "SYSREG_CLK_SELECT", 4},
    {0xBC100068, "SYSREG_PLL_FREQ", 4},
    {0xBC100078, "SYSREG_IO_ENABLE", 4},
    {0xBC10007C, "SYSREG_GPIO_ENABLE", 4},
    {0xBC300000, "INTC_PENDING0", 4},
    {0xBC300004, "INTC_RAW0", 4},
    {0xBC300008, "INTC_ENABLE0", 4},
    {0xBC300010, "INTC_PENDING1", 4},
    {0xBC300014, "INTC_RAW1", 4},
    {0xBC300018, "INTC_ENABLE1", 4},
    {0xBC300020, "INTC_PENDING2", 4},
    {0xBC300024, "INTC_RAW2", 4},
    {0xBC300028, "INTC_ENABLE2", 4},
    {0xBC500000, "HW_TIMER0", 4},
    {0xBC500010, "HW_TIMER1", 4},
    {0xBC500020, "HW_TIMER2", 4},
    {0xBC500030, "HW_TIMER3", 4},
    {0xBC600000, "SYSTIME_COUNT", 4},
    {0xBC800000, "DMAC_INT_STAT", 4},
    {0xBC800004, "DMAC_INT_TC_STAT", 4},
    {0xBC800008, "DMAC_INT_TC_CLR", 4},
    {0xBC800030, "DMAC_CONFIG", 4},
    {0xBD400000, "GE_RESET", 4},
    {0xBD400004, "GE_UNK04", 4},
    {0xBD400008, "GE_EDRAM_SIZE", 4},
    {0xBD400100, "GE_EXEC", 4},
    {0xBD400104, "GE_UNK104", 4},
    {0xBD400108, "GE_LIST_ADDR", 4},
    {0xBD40010C, "GE_STALL_ADDR", 4},
    {0xBD400110, "GE_RADDR1", 4},
    {0xBD400114, "GE_RADDR2", 4},
    {0xBD400118, "GE_VADDR", 4},
    {0xBD40011C, "GE_IADDR", 4},
    {0xBD400120, "GE_OADDR", 4},
    {0xBD400124, "GE_OADDR1", 4},
    {0xBD400128, "GE_OADDR2", 4},
    {0xBD400200, "GE_GEOMETRY_CLOCK", 4},
    {0xBD400300, "GE_UNK300", 4},
    {0xBD400304, "GE_INTR_STAT", 4},
    {0xBD400308, "GE_INTR_ENABLE", 4},
    {0xBD40030C, "GE_INTR_CLEAR", 4},
    {0xBD400310, "GE_INTR_TRIGGER", 4},
    {0xBD400400, "GE_EDRAM_ENABLED_SIZE", 4},
    {0xBDE00000, "KIRK_SIGNATURE", 4},
    {0xBDE00004, "KIRK_VERSION", 4},
    {0xBDE00008, "KIRK_ERROR", 4},
    {0xBDE0000C, "KIRK_START", 4},
    {0xBDE00010, "KIRK_COMMAND", 4},
    {0xBDE00014, "KIRK_RESULT", 4},
    {0xBDE0001C, "KIRK_STATUS", 4},
    {0xBDE0002C, "KIRK_SRC_ADDR", 4},
    {0xBDE00030, "KIRK_DST_ADDR", 4},
    {0xBE000000, "AUDIO_CTRL", 4},
    {0xBE000004, "AUDIO_HW_CTRL", 4},
    {0xBE00000C, "AUDIO_STATUS", 4},
    {0xBE140000, "LCDC_CTRL", 4},
    {0xBE240000, "GPIO_PORT_DIR", 4},
    {0xBE240004, "GPIO_PORT_READ", 4},
    {0xBE240008, "GPIO_PORT_SET", 4},
    {0xBE24000C, "GPIO_PORT_CLEAR", 4},
};

}  // namespace

const MmioRegEntry* ps2_ee_mmio_begin() { return std::begin(kPs2EeMmio); }
const MmioRegEntry* ps2_ee_mmio_end() { return std::end(kPs2EeMmio); }

const MmioRegEntry* ps2_iop_mmio_begin() { return std::begin(kPs2IopMmio); }
const MmioRegEntry* ps2_iop_mmio_end() { return std::end(kPs2IopMmio); }

const MmioRegEntry* psp_mmio_begin() { return std::begin(kPspMmio); }
const MmioRegEntry* psp_mmio_end() { return std::end(kPspMmio); }

void apply_mmio_table(BinaryView* view, const MmioRegEntry* begin, const MmioRegEntry* end) {
  if (!view) return;
  for (const MmioRegEntry* p = begin; p != end; ++p) {
    if (!view->IsValidOffset(p->addr)) continue;
    view->DefineAutoSymbol(new Symbol(DataSymbol, p->name, p->addr));
    Ref<Type> ty;
    switch (p->width) {
      case 1:
        ty = Type::IntegerType(1, false);
        break;
      case 2:
        ty = Type::IntegerType(2, false);
        break;
      case 8:
        ty = Type::IntegerType(8, false);
        break;
      case 16:
        ty = Type::IntegerType(16, false);
        break;
      default:
        ty = Type::IntegerType(4, false);
        break;
    }
    view->DefineDataVariable(p->addr, Confidence<Ref<Type>>(ty, BN_DEFAULT_CONFIDENCE));
  }
}

}  // namespace ps2psp::data
