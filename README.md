# Kernel Delta

**相同输入的 GPU 算子，换一个实现后究竟是变快了，还是变慢了？**

一个 MoonBit 库和离线命令行工具。对比两份 CUDA Event 计时表或两份 PyTorch Kineto 跟踪文件，按算子、形状、数据类型、设备分别报告。可将 Markdown 附在代码审查中，也可让持续集成根据退出码作决定。

例如，下面两行来自仓库的[合成样例](examples/base.csv)。只看总体平均值会漏掉小尺寸输入变慢的问题。

| 算子 | 输入 | 原中位数 | 新中位数 | 变化 | 判定 |
|---|---|---:|---:|---:|---|
| mish | 64×128 | 100 µs | 120 µs | +20% | slower |
| mish | 4096×512 | 500 µs | 400 µs | −20% | faster |

样例还有一组输入从 gpu0 转到 gpu1，报告会分别列出 removed 和 added，不跨设备计算百分比。

## 三分钟复现

需要 [MoonBit 工具链](https://www.moonbitlang.com/download/) 和 Node.js 20 或更新版本。测试环境为 MoonBit 1.0.0-rc3 和 Node.js 24。无第三方 npm 包，内置数据无需显卡、Python 或外部服务。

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

## 离线交互演示

完成 JS 构建后运行 `node web/build.mjs`，双击生成的 `_build/kernel-delta.html`。单文件包含编译好的 MoonBit 模块和两组公开样例，不需要启动服务器。也可选两份自己的文件，本地计算，不会发送到网络。

1. 在示例 A 中，把变化阈值从 5% 改到 20%，两项恰好处于阈值的变化会变为稳定。
2. 切到示例 B，默认每组 3 个样本。把最少样本改为 4，观察结果从变快切换为样本不足。
3. 还原为 5% 和 3 个样本，再打开下方采样脚本生成的两份 CSV。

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
- 两边格式必须一致。没有可归因的 GPU 内核时返回错误。无法匹配的 kernel 数量单独列出。精度、设备名称或编号不同均保留为不同分组。步幅、布局、标量参数或驱动变化可能影响结果，请在采样前控制这些变量。CSV 可将必要参数编码进算子标签。
- 全文件读入内存，适合短采样窗口。仅在本地分析，真实跟踪文件可能含路径、模型信息和设备标识。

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
