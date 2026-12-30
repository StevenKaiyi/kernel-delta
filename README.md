# Kernel Delta

[![CI](https://github.com/StevenKaiyi/kernel-delta/actions/workflows/ci.yml/badge.svg)](https://github.com/StevenKaiyi/kernel-delta/actions/workflows/ci.yml)
· [Mooncakes 0.1.0](https://mooncakes.io/docs/StevenKaiyi/kernel_delta)

**相同输入的 GPU 算子，换一个实现后究竟是变快了，还是变慢了？**

一个 MoonBit 库和离线命令行工具。对比两份 CUDA Event 计时表或两份 PyTorch Kineto 跟踪文件，按算子、形状、数据类型、设备分别报告。可将 Markdown 附在代码审查中，也可让持续集成根据退出码作决定。

例如，下面两行来自仓库的[合成样例](examples/base.csv)。只看总体平均值会漏掉小尺寸输入变慢的问题。

| 算子 | 输入 | 原中位数 | 新中位数 | 变化 | 判定 |
|---|---|---:|---:|---:|---|
| mish | 64×128 | 100 µs | 120 µs | +20% | slower |
| mish | 4096×512 | 500 µs | 400 µs | −20% | faster |

样例还有一组输入从 gpu0 转到 gpu1，报告会分别列出 removed 和 added，不跨设备计算百分比。

## 三分钟复现

需要 [MoonBit 工具链](https://www.moonbitlang.com/download/) 和 Node.js 20 或更新版本。测试环境为 MoonBit 1.0.0-rc3 和 Node.js 24。构建、运行和命令行测试无需安装 npm 依赖，内置数据无需显卡、Python 或外部服务。

~~~sh
git clone https://github.com/StevenKaiyi/kernel-delta.git
cd kernel-delta
moon build --release --target js
node cli.mjs examples/base.csv examples/new.csv
node cli.mjs examples/base.json examples/new.json --json
~~~

第一条对比匹配两组，发现一组退化。第二条将同次调用的多个 kernel 耗时相加，得到 20 → 10 µs，变化 −50%。合成数据中的 CPU 事件故意设成 603 µs，可以检验归因逻辑。

~~~sh
moon check --deny-warn
moon test
moon test --target wasm-gc
node --test test/cli.test.mjs
~~~

最后一条需要先构建 JS。也可以用 `npm test` 一次运行默认目标测试、构建和命令行测试。

### 验证百分比边界和跟踪归因

当前仓库在 Mooncakes 0.1.0 的基础上补充了两类检查。要复现这些检查，请使用仓库源码构建。

- 将每组各三个 1 µs 的样本换成 1.05 µs。默认阈值为 5%，变化恰好等于阈值，`--check` 返回 0。换成 1.050001 µs 后返回 1。判定为正阈值保留双精度舍入余量，设为零时严格比较。JSON 保留计算出的原始百分比。
- 两个完整的 CPU 事件共用同一 External id 时，即使其中一个缺少形状，内核也无法唯一归属。一个设备编号对应不同设备名时也有歧义。两种情况均返回格式错误，`--check` 退出码为 2。相同编号与名称的设备记录允许重复。

运行 `node --test --test-name-pattern="threshold boundary|ambiguous" test/cli.test.mjs` 可单独验证这两类输入。测试仅使用临时目录里的合成数据。

## 离线交互演示

完成 JS 构建后运行 `node web/build.mjs`，双击生成的 `_build/kernel-delta.html`。可将这一个文件复制到另一台电脑，断网使用。网页包含编译好的 MoonBit 模块和三组合成样例，也可选两份自己的文件在本地计算。

1. 在示例 A 中，把变化阈值从 5% 改到 20%，两项恰好处于阈值的变化会变为稳定。
2. 阈值恢复为 5%，切到示例 B。把最少样本从 3 改为 4，观察结果从变快切换为样本不足。
3. 最少样本恢复为 3，切到示例 C。取消勾选「按步幅分组」，两边的中位数都是 15 µs。重新勾选，连续矩阵变慢 50%，转置视图变快 25%。切换只改变两份合成记录是否含有步幅，比较结果由 MoonBit 实时计算。

[CI](.github/workflows/ci.yml) 在推送和拉取请求时检查格式、运行两个目标的 MoonBit 测试、构建 JS、测试 CLI、生成网页并检查包内容。[离线测试](test/offline.browser.mjs) 将单个 HTML 复制到空目录，在禁用网络的 Chrome 中验证三个样例、阈值设置、窄屏布局和文件导入。若要单独复测浏览器，请先安装 Chrome，执行 `npm install --no-save --no-package-lock --ignore-scripts playwright-core@1.66.1`，生成网页后运行 `node --test test/offline.browser.mjs`。

## 在另一个 MoonBit 项目中使用

在已有模块的根目录运行 `moon add StevenKaiyi/kernel_delta@0.1.0`。下面用一个测试验证 100 → 120 µs 的变化。每边各有三个相同的合成样本，预期报告一组变慢。此用法只需要 MoonBit。

在使用该库的包的 `moon.pkg` 声明测试依赖。

~~~moonbit
import { "StevenKaiyi/kernel_delta" @kd, } for "test"
~~~

将下列代码保存为同一目录下的 `consumer_test.mbt`，运行 `moon test`。业务代码需要调用这些接口时，将依赖放入普通 `import` 块即可。

~~~moonbit
///|
test "detect a 20 percent slowdown from event CSV" {
  let header = "op,shape,dtype,device,time,unit\n"
  let a = "mish,64x128,f32,gpu0,100,us\n"
  let b = "mish,64x128,f32,gpu0,120,us\n"
  guard @kd.parse_run(header + a + a + a) is Ok(before) else { fail("baseline") }
  guard @kd.parse_run(header + b + b + b) is Ok(after) else { fail("candidate") }
  guard @kd.compare(before, after) is Ok(report) else { fail("compare") }
  assert_eq(report.regressions, 1)
  assert_eq(report.rows[0].status, "slower")
  assert_eq(report.rows[0].change_pct, Some(20.0))
}
~~~

## 自己采样

有支持 CUDA 的 PyTorch 环境时，可以运行以下可选示例。

~~~sh
python examples/capture_cuda.py
node cli.mjs private/decomposed.csv private/fused.csv --check
~~~

脚本生成三组 float32 张量，对比逐步调用 softplus、tanh、乘法与直接调用 PyTorch Mish。先校验输出相符，再预热并交替测量，每组每种写法采 17 个样本。一次样本用 CUDA Event 包围 20 次重复执行，取单次平均耗时。短操作可能受主机调度、频率变化和其他负载影响，复测时保持环境一致。结果写到本地已忽略的 `private/`，避免提交原始运行数据。

## 输入约定

- **事件 CSV** 采用 UTF-8，首行为 `op,shape,dtype,device,time,unit`。每行一条独立计时样本，正有限数，单位支持 s、ms、us、µs、μs、ns。形状含逗号时用双引号包住。支持双写引号、BOM、CRLF，不支持字段内换行。标签两端的空白会去掉。
- **Kineto JSON** 支持 PyTorch Profiler 以 `record_shapes=True` 导出的 Chrome trace 子集。需要 `deviceProperties` 提供 id 和 name。通过 `args["External id"]` 连接完整的 cpu_op 和 kernel 事件，用 `Input Dims` 与 `Input type` 区分工作负载。同一调用、同一设备的 kernel 时长累加为一个样本，并发执行也累加。该值反映内核总工作时间，不能推断端到端耗时。
- 两边格式必须一致。没有可归因的 GPU 内核时返回错误。无法匹配的 kernel 数量单独列出。精度、设备名称或编号不同均保留为不同分组。如果存在非空的 `Input Strides`，工具将其附在形状字段中，按步幅分别统计。步幅缺失和步幅已知的样本不能互相配对。缺失步幅时仍需人工控制布局。请另行控制标量参数和驱动版本。CSV 可将必要参数编码进算子标签。
- 全文件读入内存，适合短采样窗口。仅在本地分析，真实跟踪文件可能含路径、模型信息和设备标识。

## 复现一次被中位数掩盖的退化

一张 64 × 64 的矩阵和它的转置视图形状相同。前者的步幅是 [64, 1]，后者是 [1, 64]。如果按形状合并，下列两版的中位数都是 15 µs，报告会把变化判为稳定。

| 布局 | 旧版每次用时 | 新版每次用时 | 分开比较 |
|---|---:|---:|---|
| 连续 | 10 µs | 15 µs | 变慢 50% |
| 转置 | 20 µs | 15 µs | 变快 25% |

每个数字各重复三次。[示例 C](examples/stride.mjs) 的元数据和时长均为合成数据。运行 `python examples/stride_replay.py` 可以用本机 PyTorch CPU Profiler 实际导出的形状、步幅和类型搭配这些合成时长，验证命令行能发现退化。先完成 JS 构建，并安装支持记录步幅的 PyTorch。脚本只在临时目录写入 trace，不需要 CUDA。也可运行 `node --test test/cli.test.mjs` 直接测试合成数据。

两侧都缺少步幅时仍按原始形状分组。一个文件中有步幅、另一个文件缺失时，报告会出现新增和缺失两行，`--check` 提示证据不足。已归因的调用若提供非空步幅列表，其长度须与输入维度列表长度相同。

## 怎样读报告

`change_pct = (新中位数 − 原中位数) / 原中位数 × 100`。MAD 是各样本与本组中位数距离的中位数。表格中的三个数字依次是中位数、MAD、样本数，前两者单位为微秒。按下表从上往下判断。

| 状态 | 触发条件 |
|---|---|
| added / removed | 只在一侧出现 |
| sparse | 任一侧小于最少样本数，默认 3 |
| stable | 变化幅度不超过指定百分比，默认 5% |
| noisy | 超过百分比阈值，但中位数差值的绝对值不超过两组中较大 MAD 的 3 倍 |
| slower / faster | 其余按变化方向标记 |

该规则用于日常筛查，没有统计显著性保证。建议对 noisy 和 sparse 增加采样，对 slower 重复独立实验。

~~~sh
node cli.mjs examples/base.csv examples/new.csv --threshold=10 --min-samples=3 --json --check
~~~

上面的命令按设计返回 1。默认只打印报告，正常执行返回 0。参数、文件或格式错误返回 2。开启 `--check` 后，发现退化优先返回 1，若没有退化但存在缺项、噪声、样本不足或未归因的内核则返回 3。JSON 中未定义的字段会省略。

## 开发说明

[CSV 解析](csv.mbt)、[内核归因](trace.mbt)、[分组统计和判定](compare.mbt) 都由 MoonBit 实现。[公开接口](pkg.generated.mbti) 包含 `parse_run` 和 `compare`。Node 负责读文件、格式化和返回退出码。Python 只用于可选采样。与基准执行器的分工是分析已有测量结果，可以独立复核别人的两份采样。

AI 辅助参与了设计、编码、测试和文档。示例数据为合成数据。欢迎以不含个人数据和专有模型信息的最小复现样例反馈边界情况。

[Apache-2.0](LICENSE)
