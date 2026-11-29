// 4-slide STC deck (Chinese), built with pptxgenjs on a theme + layouts, then the theme colors applied.
const pptxgen = require("pptxgenjs");
const { applyTheme } = require("./apply_theme.js");

const FIG = "E:/Projects/single-arm-joint-assembly-planner/docs/figures/";
const OUT = process.argv[2] || "STC_4slides.pptx";
const FONT = "Microsoft YaHei";

const THEME = {
  name: "STC",
  headFontFace: FONT,
  bodyFontFace: FONT,
  colors: {
    dk1: "1B2335", lt1: "FFFFFF", dk2: "16213A", lt2: "F1F4F8",
    accent1: "2361C4", accent2: "C2501D", accent3: "1E7A3C", accent4: "5F6779",
    accent5: "E3EBF8", accent6: "FBE8DD", hlink: "2361C4", folHlink: "5F6779",
  },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";                 // 13.333 x 7.5 in
pres.theme = { headFontFace: FONT, bodyFontFace: FONT };
pres.title = "时空冲突搜索 STC";
const C = pres.SchemeColor;
const BLUE = C.accent1, ORANGE = C.accent2, GREEN = C.accent3, GRAY = C.accent4, BLUE_BG = C.accent5, ORANGE_BG = C.accent6;

pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.32, w: 12.1, h: 0.75, fontSize: 28, bold: true,
                                color: C.text2, valign: "middle", align: "left", margin: 0 }, text: "标题" } },
  ],
  slideNumber: { x: 12.2, y: 7.0, w: 0.5, h: 0.3, fontSize: 11, color: GRAY, align: "right" },
});

let n = 0;
const name = (s) => `${s}_${++n}`;

function txt(slide, text, o) {
  slide.addText(text, Object.assign({ isTextBox: true, margin: 0, fontSize: 14, color: C.text1, valign: "top", objectName: name("text") }, o));
}
function card(slide, x, y, w, h, fill, line) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.1, fill: { color: fill },
    line: { color: line || fill, width: 1 }, objectName: name("card") });
}
function badge(slide, x, y, label, fill) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: 0.46, h: 0.46, fill: { color: fill }, line: { color: fill }, objectName: name("badge") });
  txt(slide, label, { x, y, w: 0.46, h: 0.46, fontSize: 15, bold: true, color: C.background1, align: "center", valign: "middle" });
}
function arrowDown(slide, x, y) {
  slide.addShape(pres.shapes.DOWN_ARROW, { x, y, w: 0.34, h: 0.28, fill: { color: GRAY }, line: { color: GRAY }, objectName: name("arrow") });
}

// ============================================================================================ slide 1
{
  pres.addSection({ title: "观察" });
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "观察" });
  s.addText("从问题里观察到的四条性质", { placeholder: "title" });
  txt(s, [
    { text: "问题：", options: { bold: true, color: C.text2 } },
    { text: "一次决定顺序 × 桌面位置 × 抓取，使执行时间最短；castle10 有 160 个顺序、约 10²⁹ 种（位置，抓取）组合", options: { color: GRAY } },
  ], { x: 0.6, y: 1.12, w: 12.1, h: 0.55, fontSize: 14 });

  const props = [
    ["①", "可行顺序很少，构成一张窄状态网", "稳定、插入约束把 n! 个排列压成有向无环图；frame6：720 个排列 → 48 个顺序、17 个状态", BLUE],
    ["②", "已装检查只看“装了哪些”", "装 p 时碰不碰已装零件，只和已装集合 S 有关、与先后无关 → 每条箭头预先算一次", BLUE],
    ["③", "执行时间是相邻两步之和", "两步之间只靠“上一件的抓取”相连 → 动态规划状态取（S，上一件，上一件的抓取）就是精确的", BLUE],
    ["④", "桌面冲突只在两件之间，而且很少", "占地重叠、挡路都只涉及两个零件；先不管冲突，下界离最优只差 0.6%", ORANGE],
  ];
  let y = 1.85;
  for (const [k, t, d, col] of props) {
    card(s, 0.6, y, 5.75, 1.13, C.background2);
    badge(s, 0.8, y + 0.2, k, col);
    txt(s, t, { x: 1.45, y: y + 0.14, w: 4.75, h: 0.36, fontSize: 16, bold: true, color: C.text2 });
    txt(s, d, { x: 1.45, y: y + 0.52, w: 4.75, h: 0.56, fontSize: 13, color: GRAY });
    y += 1.13 + 0.14;
  }
  s.addImage({ path: FIG + "slide_lattice.png", x: 6.65, y: 1.95, w: 6.05, h: 6.05 / 2.32, altText: "frame6 装配状态网：17 个状态、30 条箭头，绿色路径为动态规划选出的顺序", objectName: "lattice_figure" });
  txt(s, "frame6 的装配状态网：节点 = 已装集合，箭头 = 再装一件", { x: 6.65, y: 4.62, w: 6.05, h: 0.3, fontSize: 12, color: GRAY, align: "center" });
  card(s, 6.65, 5.15, 6.05, 1.5, BLUE_BG);
  txt(s, [
    { text: "①②③ → ", options: { bold: true, color: BLUE } },
    { text: "只要先不管桌面冲突，顺序、位置、抓取能用一次动态规划精确求出", options: { color: C.text1, breakLine: true } },
    { text: "④ → ", options: { bold: true, color: ORANGE } },
    { text: "被放掉的只是少量两两冲突，事后逐个处理即可", options: { color: C.text1 } },
  ], { x: 6.9, y: 5.32, w: 5.6, h: 1.2, fontSize: 14, paraSpaceAfter: 6 });
  s.addNotes("这一页讲从问题里观察到的四条性质。第一，可行顺序很少：稳定性和插入约束把 n 的阶乘个排列压成一张很窄的状态网，frame6 只有 48 个顺序、17 个状态，castle10 也只有 160 个顺序、29 个状态，在网上做一次动态规划只要几毫秒。第二，装 p 时会不会碰已装零件只看已装的是哪些零件，与先后无关，所以每条箭头预先算一次即可。第三，执行时间是相邻两步之和，两步之间只靠上一件的抓取相连，所以动态规划状态记住已装集合、上一件和上一件的抓取，就能连顺序、位置、抓取一起精确优化。第四，唯一没法放进动态规划的是桌上零件之间的冲突，它只涉及两个零件，而且很少：先不管冲突，得到的下界离最优只差 0.6%。");
}

// ============================================================================================ slide 2
{
  pres.addSection({ title: "方法" });
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "方法" });
  s.addText("时空冲突搜索 STC：布局在外，顺序在内", { placeholder: "title" });
  // left: the loop
  card(s, 0.6, 1.3, 6.1, 0.95, BLUE_BG, BLUE);
  txt(s, "① 先不管桌上冲突，做动态规划", { x: 0.85, y: 1.42, w: 5.7, h: 0.34, fontSize: 16, bold: true, color: BLUE });
  txt(s, "得到完整方案（顺序 + 位置 + 抓取）和下界 f", { x: 0.85, y: 1.8, w: 5.7, h: 0.32, fontSize: 14, color: C.text1 });
  arrowDown(s, 3.48, 2.33);
  card(s, 0.6, 2.69, 6.1, 0.95, C.background2, "D5D9E0");
  txt(s, "② 检查方案：桌上有没有两个零件冲突", { x: 0.85, y: 2.81, w: 5.7, h: 0.34, fontSize: 16, bold: true, color: C.text2 });
  txt(s, "先查占地重叠（查表），再查挡路（GPU，按需计算并缓存）", { x: 0.85, y: 3.19, w: 5.7, h: 0.32, fontSize: 14, color: C.text1 });
  arrowDown(s, 1.95, 3.72);
  arrowDown(s, 5.0, 3.72);
  card(s, 0.6, 4.08, 2.98, 1.2, ORANGE_BG, ORANGE);
  txt(s, "③ 有冲突：只为这一对加规矩", { x: 0.78, y: 4.18, w: 2.65, h: 0.34, fontSize: 14, bold: true, color: ORANGE });
  txt(s, "分成互不重叠的子节点，各自回到 ①", { x: 0.78, y: 4.56, w: 2.65, h: 0.62, fontSize: 13, color: C.text1 });
  card(s, 3.72, 4.08, 2.98, 1.2, "E1F2E6", GREEN);
  txt(s, "无冲突：这就是最优解", { x: 3.9, y: 4.18, w: 2.65, h: 0.34, fontSize: 14, bold: true, color: GREEN });
  txt(s, "节点按 f 从小到大取，第一个无冲突方案即最优", { x: 3.9, y: 4.56, w: 2.65, h: 0.62, fontSize: 13, color: C.text1 });
  card(s, 0.6, 5.5, 6.1, 1.2, C.background2);
  txt(s, [
    { text: "为什么是最优", options: { bold: true, color: C.text2, breakLine: true } },
    { text: "f 是下界（只少查了冲突）；分枝不丢任何可行方案；按 f 从小到大取，第一个无冲突的方案不劣于其余所有节点", options: { color: GRAY } },
  ], { x: 0.85, y: 5.62, w: 5.7, h: 1.0, fontSize: 13, paraSpaceAfter: 4 });
  // right: space / time
  s.addImage({ path: FIG + "slide_conflict.png", x: 7.0, y: 1.3, w: 5.7, h: 5.7 / 2.143, altText: "冲突示意：q 挡住取 p 的路；空间化解 q 换位置；时间化解 q 先装走", objectName: "conflict_figure" });
  txt(s, "同一个冲突，可以从空间或时间上化解，所以叫“时空冲突”", { x: 7.0, y: 4.0, w: 5.7, h: 0.3, fontSize: 12, color: GRAY, align: "center" });
  card(s, 7.0, 4.45, 5.7, 1.05, C.background2);
  txt(s, [
    { text: "占地冲突（p 在 x 与 q 重叠，只能空间化解）", options: { bold: true, color: C.text2, breakLine: true } },
    { text: "A：q 避开 p@x　　B：q 留在附近，p 换掉位置 x", options: { color: C.text1 } },
  ], { x: 7.2, y: 4.55, w: 5.3, h: 0.88, fontSize: 13, paraSpaceAfter: 4 });
  card(s, 7.0, 5.62, 5.7, 1.08, ORANGE_BG);
  txt(s, [
    { text: "挡路冲突（后装的 q 挡住 p 的选项 o）", options: { bold: true, color: ORANGE, breakLine: true } },
    { text: "T（时间）：q 先装　S1：q 避开　S2：q 留下，p 换掉 o", options: { color: C.text1 } },
  ], { x: 7.2, y: 5.72, w: 5.3, h: 0.9, fontSize: 13, paraSpaceAfter: 4 });
  s.addNotes("把四条性质合起来就是 STC。主循环三步：第一步，在当前节点里先不管桌面冲突，在状态网上做一次动态规划，直接得到完整方案和它的代价 f，这是下界。第二步，检查这个方案有没有桌面冲突。第三步，有冲突就只针对冲突的那一对零件加一条规矩，分成互不重叠的子节点，各自回到第一步；没有冲突，它就是最优。节点按 f 从小到大取。冲突的化解方式有两种：空间上换位置，或者时间上让挡路的零件先装走，这就是时空冲突这个名字的来源。占地冲突只能空间化解，分两支；挡路冲突多一支时间分枝，分三支。最优性三步：f 是下界；分枝不丢可行方案；按 f 从小到大取，第一个无冲突方案就是最优。");
}

// ============================================================================================ slide 3
{
  pres.addSection({ title: "例子" });
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "例子" });
  s.addText("frame6 实例：弹出 5 个节点、0.5 秒得到证明过的最优", { placeholder: "title" });
  s.addImage({ path: FIG + "slide_search.png", x: 0.75, y: 1.2, w: 11.85, h: 11.85 / 2.15, altText: "frame6 搜索树：根节点 12.7051，经 4 次占地分枝，第 5 次弹出得到无冲突方案 12.7765 秒；右侧为根节点和最优方案的桌面俯视图", objectName: "search_figure" });
  s.addNotes("这是 frame6 真实的搜索过程。根节点先不管冲突，动态规划给出 12.7051 秒，但 B、AB、BC 都挤在离机器人最近的那个位置，右上图红圈。第一个冲突是 B 和 AB 占地重叠，分成 AB 让开、B 让开两支。按 f 从小到大，依次处理了三次重叠，第 5 次弹出得到 12.7765 秒的方案，没有冲突，就是最优，右下图。灰色节点的 f 都不小于 12.7765，不用展开。整个过程只做了 10 次动态规划、0.5 秒。顺序始终是 C、A、B、AB、BC、CA，由动态规划在节点内求出，外层分枝只在决定谁占好位置、谁让开。");
}

// ============================================================================================ slide 4
{
  pres.addSection({ title: "对比与结果" });
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "对比与结果" });
  s.addText("为什么更快：同一张状态网，之前逐件搜，现在整体求", { placeholder: "title" });
  const cols = [
    ["之前：状态网逆向搜索", C.background2, "D5D9E0", C.text2,
     ["从后往前，逐件定位置", "动态规划只估下界", "每步在几百个位置里分枝", "欧氏代价，抓取不参与"]],
    ["现在：时空冲突搜索 STC", BLUE_BG, BLUE, BLUE,
     ["每个节点就是完整方案", "动态规划直接给出方案", "只在冲突的零件对上分枝", "关节时间，抓取一起优化"]],
  ];
  cols.forEach(([t, fill, line, tc, items], i) => {
    const x = 0.6 + i * 3.12;
    card(s, x, 1.3, 2.98, 2.5, fill, line);
    txt(s, t, { x: x + 0.2, y: 1.42, w: 2.6, h: 0.36, fontSize: 15, bold: true, color: tc });
    txt(s, items.map((it, k) => ({ text: it, options: { bullet: true, breakLine: k < items.length - 1 } })),
        { x: x + 0.2, y: 1.88, w: 2.62, h: 1.8, fontSize: 13, color: C.text1, paraSpaceAfter: 6 });
  });
  card(s, 0.6, 3.95, 6.1, 2.75, C.background2);
  txt(s, "castle10：减少的是“联合搜索”这一块", { x: 0.85, y: 4.1, w: 5.7, h: 0.34, fontSize: 15, bold: true, color: C.text2 });
  txt(s, "948.5 → 84.4 s", { x: 0.85, y: 4.6, w: 2.75, h: 0.5, fontSize: 22, bold: true, color: BLUE });
  txt(s, "搜索时间，快 11.2 倍", { x: 0.85, y: 5.12, w: 2.75, h: 0.3, fontSize: 12, color: GRAY });
  txt(s, "425,035 → 3,873", { x: 3.7, y: 4.6, w: 2.85, h: 0.5, fontSize: 22, bold: true, color: BLUE });
  txt(s, "弹出次数，少两个数量级", { x: 3.7, y: 5.12, w: 2.85, h: 0.3, fontSize: 12, color: GRAY });
  txt(s, "搜索时间 ≈ 节点数 × 每节点代价：之前 425,035 × 约 2.2 ms；现在 6,654 次动态规划 × 约 10.7 ms + GPU 挡路检查 12 s",
      { x: 0.85, y: 5.6, w: 5.7, h: 0.95, fontSize: 13, color: C.text1 });
  // right: results table
  txt(s, "结果（之前主线 → 现在 STC）", { x: 7.0, y: 1.3, w: 5.7, h: 0.36, fontSize: 15, bold: true, color: C.text2 });
  const H = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text2 }, fontSize: 13, align: "center", valign: "middle" } });
  const cell = (a, b) => ({ text: [
    { text: a, options: { fontSize: 13, color: C.text1, breakLine: true } },
    { text: b, options: { fontSize: 11, color: ORANGE } } ], options: { align: "center", valign: "middle" } });
  const model = (t) => ({ text: t, options: { bold: true, fontSize: 13, color: C.text2, valign: "middle" } });
  const rows = [
    [H("模型"), H("全流程"), H("其中搜索"), H("执行时间")],
    [model("castle10"), cell("22.4 → 5.7 min", "−75%"), cell("949 → 84 s", "快 11.2 倍"), cell("29.12 → 21.67 s", "−25.6%")],
    [model("frame8"), cell("5.3 → 3.3 min", "−38%"), cell("9.6 → 1.3 s", "快 7.6 倍"), cell("20.93 → 17.65 s", "−15.7%")],
    [model("frame6"), cell("3.8 → 2.5 min", "−33%"), cell("3.1 → 0.5 s", "快 5.8 倍"), cell("15.52 → 13.39 s", "−13.7%")],
  ];
  s.addTable(rows, { x: 7.0, y: 1.78, w: 5.7, colW: [1.05, 1.6, 1.35, 1.7], rowH: [0.45, 0.78, 0.78, 0.78],
                     border: { type: "solid", pt: 0.75, color: "D5D9E0" }, fill: { color: C.background1 }, margin: 0.06, objectName: "results_table" });
  card(s, 7.0, 4.85, 5.7, 1.85, BLUE_BG);
  txt(s, [
    { text: "执行也更快：", options: { bold: true, color: BLUE } },
    { text: "直接按关节时间优化、抓取一起选，验证后的执行时间少 13.7%–25.6%。", options: { color: C.text1, breakLine: true } },
    { text: "执行时间 = cuRobo 规划 + 网格检查验证通过的方案时长；最优相对于离散候选和关节时间下界。", options: { color: GRAY, fontSize: 12 } },
  ], { x: 7.2, y: 4.97, w: 5.3, h: 1.6, fontSize: 13, paraSpaceAfter: 6, valign: "middle" });
  s.addNotes("之前的主线也用这张状态网，但动态规划只用来估下界，方案是从最后一件往前一件一件、一个位置一个位置搜出来的，每一步都要在几百个位置里分枝，castle10 弹出了 42.5 万次、搜索 949 秒。STC 的每个节点就是完整方案，只在冲突处分枝，弹出 3873 次、搜索 84 秒。搜索时间约等于节点数乘以每个节点的代价：STC 每个节点更贵，一次动态规划约 10.7 毫秒，但节点数少了两个数量级。右边是三个模型的结果：全流程 castle10 从 22.4 分钟降到 5.7 分钟；验证后的执行时间也少了 13.7% 到 25.6%，因为直接按关节时间优化并一起选抓取。");
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
