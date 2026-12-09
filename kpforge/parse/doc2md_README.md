# doc2md — Word（`.doc` / `.docx`）→ Markdown

本机没有 pandoc / LibreOffice / antiword 时的备用转换器：

- **`.doc`**（Word 97-2003）：直接解析 OLE2 复合文档，读取 Word 的 FIB、片段表
  （CLX/PlcPcd）、样式表（STSH）与段落属性页（PAPX FKP）。
- **`.docx`**（Word 2007+）：用 `zipfile` + `xml.etree` 读 OOXML 包
  （`word/document.xml`、`word/styles.xml`、关系表里登记的 `word/media`）。

格式按文件内容自动识别，两种格式可以混在一条命令里。

**零第三方依赖**（仅 Python 3.8+ 标准库），单文件，可直接拷走。

## 用法

```bash
# 转换到源文件同目录（生成同名 .md，流程图另存为 <名字>-流程图.png）
python3 _tools/doc2md/doc2md.py 合同/说明.doc
python3 _tools/doc2md/doc2md.py 合同/说明.docx

# 两种格式混合批量
python3 _tools/doc2md/doc2md.py 目录/*.doc 目录/*.docx

# 指定输出目录
python3 _tools/doc2md/doc2md.py -o out/ 目录/*.doc
```

## 输出约定

| 项目 | 处理方式 |
| --- | --- |
| 标题 | `标题`（Title）→ `#`；`标题 N` → `#`×(N+1)；正文标题段落（首段）恒为 `#` |
| 误用样式 | 有些文档把「一、适用团队」套成了 `目录 1`，按标题处理为 `##` |
| 目录 | 「目录」标题、TOC 域及其结果全部丢弃（标题本身已能生成目录） |
| 表格 | 一个 Word 表格 → 一张 Markdown 表；单元格内多段落用 ` <br>` 连接 |
| 嵌套表格 | Markdown 无法嵌套，按行压平成 `序号 ｜ 场景 ｜ 资料` 单行内容 |
| 图片 | 取 OLE `Data` 流里的第一张 PNG，存为 `<名字>-流程图.png`，引用 `![流程图](<...>)` |
| 合并单元格 | 续格留空；加 `-m` 后写成 `（同上）`（纵向续格）／`（同左）`（跨列），与真空单元格区分开 |
| 跨列单元格 | 按 `w:gridSpan` 展开成对应列数，保证整行列数对齐（否则内容会挤到错误的列） |
| 转义 | 单元格内 `|` → `\|`，`<` → `\<`，避免被当成表格分隔符 / HTML 标签 |
| 编号 | 原文的 `1、`、`（1）` 一律逐字保留，不改写成 Markdown 列表 |

## 合并单元格（`-m` / `--fill-merged`）

Markdown 没有行列合并，所以「被合并掉的格子」和「原文里就是空的格子」默认都写成空，
下游分不清。加 `-m` 后：

```markdown
| 场景分类 | 场景 | 内容 |
| --- | --- | --- |
| 质疑结清规则 | 为什么…被引导办成了分期 | 您好，优质客户… |
| （同上） | 客户办理了前端再分期… | 您好，因您办理的再分期… |
```

- **纵向合并**：续格写 `（同上）`。
- **横向合并**：`w:gridSpan` 覆盖的列写 `（同左）`，同时把该格按跨列数展开，
  这样整行列数始终等于表格网格宽度（默认模式下这些格子是空字符串，同样展开）。
- **`.docx` 是精确的**（`w:vMerge` / `w:gridSpan`）；**`.doc` 的纵向合并是推断的**：
  续格的 TC80 标记在这批文件里没有按规范布局写入（这也是 `Doc.tdef()` 取不到
  TC80 的原因），所以用「该格为空、且同列上方有内容」来推断。规则在语料上和对应
  `.docx` 的 `w:vMerge` **逐格一致（74 个续格，零误报）**，但理论上无法把「合并续格」
  和「恰好位于有内容单元格下方的真空格」区分开 —— 需要判据严格时，`.doc` 请不要加 `-m`。

## 实现要点（改代码前先看这里）

### .docx

1. **目录**：Word 把自动目录包在 `w:sdt` 内容控件里（`docPartGallery` 为
   `Table of Contents`），整块跳过；标题本身已能生成目录。
2. **标题**：样式名 `Heading`/`Heading N`、`标题 N` 按级别映射；首段无条件当 `#` 标题
   （有些文件把标题误套了 `TOC 标题` 样式）。
3. **表格**：`w:tr`/`w:tc` 直译，`w:vMerge` 的续接单元格留空；单元格里嵌套的表格
   压平成 ` ｜ ` 分隔的多行（单元格内段落换行用 `<br>` 保留）。
4. **图片**：正文里 `a:blip`/`v:imagedata` 的关系 id 查 `document.xml.rels` 取
   `word/media/*`；只取 PNG，WMF/OLE 对象跳过（避免生成坏链接）。
5. **自动编号**：`word/numbering.xml` 里只有“编号模板”（`w:lvlText` 如 `%1、`）而没有
   最终数字，`Numbering` 类按 `w:abstractNum`/`w:num` 重建计数器：同级递増、更深层
   归位、`w:startOverride` 生效、`w:isLgl` 强制阿拉伯数字。`numFmt` 支持
   decimal / decimalZero / decimalFullWidth / decimalEnclosedCircle(①②) /
   chineseCounting(一二三) / chineseLegalSimplified(壹贰叁) / ideographTraditional(甲乙丙) /
   ideographZodiac(子丑) / lower|upperLetter / lower|upperRoman / bullet / none，
   其余按阿拉伯数字兜底；`w:suff` 为 `tab`/`space` 时补一个空格，`nothing` 不补。
   项目符号里的 Symbol 字体私有区码位会映射成 `•` 等可见字符。
   `.doc` 侧的自动编号见上一节。两边共用同一套数字格式化与计数器逻辑。
5. **空白**：`w:tab` → 空格，`w:br` → 换行，不间断空格 `\xa0` → 普通空格，
   与 `.doc` 侧的字符映射保持一致。

### .doc

1. **PN 解码**：`PlcBtePapx` 的 `rgpn` 是 4 字节 `PnFkpPapx`，页号为低 22 位。
   按 2 字节读会让一半的属性页错位（表现为某些段落拿不到样式 / 表格错行）。
2. **BX 步长**：属性页里 run 的偏移量数组常规是 1 字节步长，但部分生成器（WPS 等）
   写成 13 字节步长。`_bx_array()` 用“命中数量最多”的方式自适应识别。
3. **PAPX 长度**：`cw` 以 2 字节为单位（`cw*2` 才是 grpprl 字节数），`cw==0` 时长度在下一字节。
4. **sprm 切分**：变长 sprm（spra=6）的长度可能是 1 字节或 2 字节，`walk_sprms()`
   用回溯选择“能解析到 grpprl 末尾”的切法，避免整段属性串错位。
5. **表格行结束**：行尾（fTtp）段落带 `sprmTDefTable`(0xD608)。某些文件的该 sprm
   操作数不符合严格布局，因此同时用原始属性字节扫描 `08 d6` 作为兜底
   （`Doc.has_tdef()`）；`sprmPItap`(0x6649) 判断段落是否在表内。
6. **字符集**：压缩片段按 GBK/GB18030 解码，非压缩片段按 UTF-16LE。
7. **自动编号**：`plcfLst`（LIST 定义）+ `plfLfo`（ilfo→lsid 映射）+ PAPX 里的
   `sprmPIlfo`(0x460B) / `sprmPIlvl`(0x260A)。`DocLists` 按 lsid 维护多级计数器，
   子级在父级推进后归位（`fNoRestart` 标记的层级例外），模板里的 0x00–0x08 字符就是
   各级计数器占位符，`nfc` 编号格式码映射到与 `.docx` 相同的格式化函数
   （0 阿拉伯、1/2 罗马、3/4 字母、18 圆圈、22 前导零、23 项目符号、33+ 中文、
   34+ 中文大写数字、30 甲乙、31 子丑……）。
   两个注意点：**非** `fSimpleList` 的列表按规范固定写满 9 级 LVL，读的时候据此确定
   下一张表从哪开始；若某个生成器只写了它用到的少数几级，解析会退回“按顺序尽量多读”
   的兜底模式（单列表仍然正确，多列表可能把级别挪到相邻列表）。

## 已验证

同一批文档的 `.doc` 与 `.docx` 两份各 6 个文件全部回归通过：生成的 Markdown 与人工
核对过的成品**逐字节一致**（含 15 张表、嵌套表压平、纵向合并、3 张流程图 PNG
逐字节相同）。

```bash
# 自动编号单元测试（.doc 侧编号逻辑；语料里的编号是写死的，故用构造数据）
python3 _tools/doc2md/tests/test_numbering_doc.py

# 合并单元格单元测试（构造一份带 vMerge / gridSpan 的 .docx）
python3 _tools/doc2md/tests/test_merged_cells.py

# 回归命令（.doc 一份、.docx 一份，都与成品比对）
python3 _tools/doc2md/doc2md.py -o /tmp/chk tests/data/提前结清DOCS/*.doc
python3 _tools/doc2md/doc2md.py -o /tmp/chk tests/data/提前结清DOCS/*.docx

# 自动编号回归（这批文档的编号是写死的，故另造样例）
python3 _tools/doc2md/tests/make_numbering_docx.py /tmp/编号测试.docx
python3 _tools/doc2md/doc2md.py -o /tmp /tmp/编号测试.docx && cat /tmp/编号测试.md
```

自动编号样例应输出：`1、 第一项 / 2、 …`、多级 `4.1`、中文起始 3 的 `三、四、五、`、
圆圈 `①②③`、`（1）`（suff=nothing 不补空格）、项目符号 `•`、罗马 `I. II.`，
表格单元格内的编号继续累加。

合并单元格回归（两种格式相互印证）：

```bash
python3 _tools/doc2md/doc2md.py -m -o /tmp/a tests/data/提前结清DOCS/*.doc
python3 _tools/doc2md/doc2md.py -m -o /tmp/b tests/data/提前结清DOCS/*.docx
diff -r /tmp/a /tmp/b     # 应无差异（.doc 推断 == .docx 精确），共 74 个（同上）
```

`.doc` 侧测试覆盖：多级计数与父级推进后归位、`nfc` 中文/圆圈/前导零、`ixchFollow=2`
不补空格、`ilfo=0` 不加编号、grpprl 两种书写顺序都能解析、级别数少于 9 的兜底、
空表与垃圾数据不抛异常，以及 `sprmPIlfo`/`sprmPIlvl` → 正文前缀的接线。