# 两个开源人脸模型

`scripts/portrait.py` 用它们在本机找脸、比较两张脸像不像。照片不发给别人，也不保存人脸数据。

| 文件 | 做什么 | 出处 | 许可证 | SHA-256 |
| --- | --- | --- | --- | --- |
| `face_detection_yunet_2023mar.onnx` | 找脸（YuNet） | [opencv_zoo/models/face_detection_yunet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | MIT，见 `LICENSE-face_detection_yunet.txt` | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |
| `face_recognition_sface_2021dec_int8.onnx` | 认人（SFace，8 位量化版） | [opencv_zoo/models/face_recognition_sface](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) | Apache-2.0，见 `LICENSE-face_recognition_sface.txt` | `2b0e941e6f16cc048c20aee0c8e31f569118f65d702914540f7bfdc14048d78a` |

文件原样取自 OpenCV Zoo，没有改动。脚本每次加载前会核对 SHA-256，对不上就停。
