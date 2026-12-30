# Netlib LP 测试集

本目录包含 90 个可在 [Netlib 官方参考表](README.netlib) 中查到目标值的 MPS 模型。批量测试时只扫描本目录下的 `*.mps`，按文件名去掉扩展名后忽略大小写匹配表中的问题名。DFL001 的参考值后带有脚注标记 `**`。

额外的 [STANDGUB](extra/standgub.mps) 含 GUB 标记，官方表没有列出最优目标值。请单独测试，避免将表中的文件大小误读为目标值。

模型来自 [COIN-OR Data-Netlib](https://github.com/coin-or-tools/Data-Netlib/tree/f1cc423067407d55d579c9c35fb01edf860dbc24)，已解压并保留原始内容。为匹配官方表中的 VTP.BASE，将 `vtpbase.mps` 改名为 `vtp.base.mps`。

[Netlib 原始说明](https://www.netlib.org/lp/data/readme) 列出了各模型的贡献者和数值注意事项。COIN-OR 的 [构建系统许可证](https://github.com/coin-or-tools/Data-Netlib/blob/f1cc423067407d55d579c9c35fb01edf860dbc24/LICENSE) 明确排除了模型文件。
