# CIFAR-10 图像分类基础实验

## 报告与实验结果

- `李昭其_当代人工智能实验报告三.docx` 为实验报告；`runs/baseline_50epochs` 包含固定学习率基准的训练曲线、混淆矩阵及误分类记录。
- `runs/comparison_20261125/comparison.csv` 汇总五组增强对照；全部增强组使用 `all_retry1` 的结果。`runs/20261112_132359` 为未启用早停的原有增强基准，`runs/color_jitter_no_early_stop` 为色彩抖动关闭早停的补测。
- `runs/plateau_baseline`、`runs/plateau_patience1` 及带 `50epochs`、`70epochs` 后缀的目录记录学习率调度对照。70 轮是上限：耐心值 1 在第 42 轮早停，最佳验证准确率为 84.46%；耐心值 2 在第 56 轮早停，最佳验证准确率为 85.31%。
- `学习率调度_多随机种子.csv` 和对应图片汇总 50 轮上限下三个种子的结果，其他种子的原始记录位于 `runs/lr_multiseed_*`。`runs/gradcam_baseline` 包含基准模型的 Grad-CAM 结果。

## 实验设置

- 将官方 50,000 张训练图像按类别分层划分为 40,000 张训练集和 10,000 张验证集；官方 10,000 张测试图像仅用于最终评估。
- 训练集使用随机裁剪（填充 4 像素）、随机水平翻转、色彩抖动（亮度和对比度各为 0.2）、随机擦除（概率 0.5，不改变标签），并在每个批次内使用 MixUp 混合两张图片及其标签。全部数据使用 `ToTensor` 和 `(0.5, 0.5, 0.5)` 均值、标准差归一化。验证集和测试集不使用随机增强。
- 三组卷积、BatchNorm、ReLU、最大池化后，接全连接层和 Dropout（0.3），输出 10 类。
- 使用交叉熵损失、Adam 优化器，默认学习率 0.001、批次大小 64、最多训练 30 轮、随机种子 42。
- 普通训练默认使用 `ReduceLROnPlateau`：验证损失连续超过 2 轮未达到调度器的改善阈值时，将下一轮学习率乘以 0.5。早停仍监控验证准确率，两者指标不同，早停可能在学习率调整后的效果显现前触发。
- 以验证集准确率选取模型，准确率相同时选择验证损失更低的模型。测试集不参与模型选择。
- 默认启用早停：如果连续 5 轮验证准确率相对上一次有效改善的准确率没有提升至少 0.001（0.1 个百分点），则停止训练。细小的提升可以累积；最佳模型仍按实际最高准确率保存，即使改善不足 0.001。

## 运行

在项目目录下激活专用 Conda 环境后执行：

```powershell
conda activate cifar10-lab
python train.py
```

首次运行需要联网下载 CIFAR-10，默认存放在当前目录的 `data` 文件夹。默认使用 CUDA，如果 CUDA 不可用程序会报错，不会自动转为 CPU。仅在明确需要时可使用 `python train.py --device cpu`。

可用 `python train.py --help` 查看参数。例如，`python train.py --epochs 30 --batch-size 64 --seed 42`。MixUp 默认使用 `--mixup-alpha 0.2`，设置 `--mixup-alpha 0` 可关闭。批次只有一张图片时不使用 MixUp。色彩抖动和随机擦除默认启用，可分别通过 `--no-color-jitter` 和 `--no-random-erasing` 关闭。这些设置属于实验变量，调整参数应依据验证集而不是测试集。

早停参数可通过 `--early-stopping-patience` 和 `--early-stopping-min-delta` 调整，例如 `python train.py --early-stopping-patience 8 --early-stopping-min-delta 0.001`；设置 `--early-stopping-patience 0` 可以关闭早停。无论是否提前停止，最终都加载最佳模型进行测试。

学习率调度可通过 `--lr-patience` 和 `--lr-factor` 调整，`--lr-scheduler none` 可关闭。`history.csv` 的 `learning_rate` 是该轮训练实际使用的学习率；验证后触发的调整从下一轮生效。为了给调度后的训练留出时间，可以适当增大早停耐心值。

PyTorch 2.0.1 的安全权重加载过程可能在内部触发 `TypedStorage` 弃用警告。程序只在加载模型时屏蔽这一特定警告，仍使用 `weights_only=True`；升级到兼容的较新 PyTorch 和 torchvision 版本也可能解决该警告。

## 增强策略对比

运行 `python compare_augmentations.py`，依次训练以下五组；每组均保留原有随机裁剪和水平翻转：

| 组别 | MixUp | 色彩抖动 | 随机擦除 |
| --- | --- | --- | --- |
| baseline | 关闭 | 关闭 | 关闭 |
| mixup | 开启 | 关闭 | 关闭 |
| color_jitter | 关闭 | 开启 | 关闭 |
| random_erasing | 关闭 | 关闭 | 开启 |
| all | 开启 | 开启 | 开启 |

各组使用相同的种子、数据划分、模型、优化器、训练轮数上限及早停设置。对比脚本默认使用 `--lr-scheduler none`，与原有固定学习率实验一致；也可指定 `--lr-scheduler plateau`，让五组统一使用学习率调度。默认最多训练 30 轮；可用 `python compare_augmentations.py --help` 查看参数，例如 `--epochs 30 --seed 42 --early-stopping-patience 5`。整个对比需要依次训练五次，耗时较长。每组完成后会更新 `runs/comparison_日期_时间/comparison.csv` 和 `validation_comparison.png`，各组的日志及完整训练结果保存在同一目录下。如果某组失败，程序停止并保留已完成的结果及失败日志。

对比中断后，可使用 `python compare_augmentations.py --resume --output-dir runs/comparison_日期_时间` 继续。此前更改过的参数也需以相同的值传入。已完成的组会直接复用；未完成的组从头训练，保存到新的 `组名_retry序号` 目录，不会覆盖中断前的记录。汇总表的 `run_dir` 列记录各组使用的实际目录。

比较时主要依据最佳验证准确率和验证曲线；表中的测试准确率仅用于报告各组最终评估，不应用测试集选择策略。单次固定种子的结果只能作为初步对比，建议更换种子重复实验后再判断策略是否稳定。

## Grad-CAM

无需重新训练，可以加载已有的最佳模型，例如：

```powershell
python gradcam.py --checkpoint runs/comparison_20261125/baseline/best_model.pt
```

脚本按测试集顺序各选取前 4 个预测正确和错误的样本，基于最后一个卷积层和模型预测类别生成热力图。`--examples-per-group` 可调整样本数，`--device cpu` 可切换 CPU。输出目录中的 `gradcam_correct.png` 和 `gradcam_incorrect.png` 展示原图及热力图，`samples.csv` 和 `config.json` 记录样本和设置。热力图体现模型对预测类别的局部敏感性，不等于因果解释或精确的目标分割。

学习率调度会改变训练过程：短流程测试只能确认调度逻辑正确，若要评价它是否提高准确率，需要在相同条件下重新训练调度版本，并与已有固定学习率基准比较。Grad-CAM 使用已训练模型计算梯度，不修改模型权重，因此不需要重新训练。

## 输出

每次运行会创建独立的 `runs/日期_时间` 文件夹，避免覆盖已有实验；也可通过 `--output-dir` 指定一个尚不存在的目录。

- `config.json`：实验配置、设备和模型参数量。
- `history.csv`、`training_curves.png`：逐轮训练和验证损失及准确率。
- `best_model.pt`：验证集上选出的模型权重。
- `summary.json`、`class_accuracy.csv`：最佳验证结果、实际训练轮数、是否提前停止、测试集总准确率和各类准确率。
- `confusion_matrix.csv`、`confusion_matrix.png`：行表示真实类别，列表示预测类别。
- `misclassifications.csv`、`misclassifications.png`：全部误分类记录以及按测试集顺序展示的前 12 个误分类样本。

训练准确率是在训练模式和随机增强下计算的；使用 MixUp 时，它是对两张原图标签分别计算的准确率按混合比例加权得到的，不能与普通准确率直接比较。验证准确率在评估模式、无随机增强下计算。固定随机种子有助于复现，但不同硬件或软件版本不保证完全一致。
