# 参与开发

从[环境配置](docs/01-环境配置.md)开始。使用 Python 3.11 或 3.12，在项目根目录运行以下检查。依赖安装好后，测试使用模拟图片和临时目录，无需网络、数据集或预训练权重。

```bash
python -m pip check
python model.py
python check_project.py
python -m unittest discover -s tests -v
git diff --check
```

- 修改训练、评估或预测接口时，请为成功和失败路径补充测试，更新 README 与对应教程。保留旧版权重的加载能力，变更模型结构时请注明兼容范围。
- 提交前用 `git status --short` 核对清单。数据集、个人图片、模型权重和实验输出留在本地。发布模型时使用 GitHub Releases，并记录文件校验值。
- 提交问题时，请提供复现命令、Python 和依赖版本、设备、预期行为与实际输出。删除日志中的个人路径和凭据。
- 提交合并请求时，请说明修改原因、验证步骤和实验配置。对照实验只改变待比较因素，明确区分验证集与测试集成绩。

[自动测试](.github/workflows/test.yml)在推送和合并请求时使用 Linux CPU 环境验证两个 Python 版本。
