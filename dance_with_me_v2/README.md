# Dance With Me 2

[打开游戏](https://dance-with-me-v2.vercel.app) · 50 首器乐舞曲 · 67 分 06 秒 · 5 个舞台

这是独立的 V2。它使用自己的曲库、角色、动作和计分逻辑，与相邻的 V1 项目分开部署。
第一首 **Sunset Rush** 长 90 秒，112 BPM，含 78 个评分动作。

## 开始跟跳

1. 在大屏浏览器打开游戏。也可以用电脑打开游戏，再把电脑画面镜像到电视。
2. 选歌后点「开始跳舞」→「本机摄像头」，或者点右上角的「手机配对」。
   配对时用同一 Wi-Fi 下的手机扫码，开启前置摄像头，把手机放在大屏旁，保持网页在前台。
3. 在拍摄设备上看镜像预览，调整站位让手脚都入镜。双手举高 1 秒自动开始。
   摄像头传来画面后就能点「开始跟跳」，即使只看到脸也可以先开始，身体入镜后才会计分。
   手机配对时可在手机点「开启大屏预览」，把镜像画面显示到大屏。
   开跳后镜像缩到舞台侧边。点右上角的小窗图标或按 M 隐藏和显示，评分不受影响。
   如果浏览器要求点击后才能播放音乐，在大屏点「继续」。
4. 按屏幕方向做镜像动作。圆环收拢时到位，旁边的小图是再下一个动作。
   空格暂停或继续，Esc 暂停或返回。手机配对后还可以在手机上暂停、继续和切到下一首。
5. 结束后打开「动作复盘」。默认显示得分最低的一拍，可用滑块或箭头逐个查看。
   目标图上的颜色与同一部位的分数对应。复盘读数只保留到离开本局。

「自由练习」只看领舞。「模拟跟跳」会把模拟动作送进同一个评分器。两者均无需摄像头，
也不会更新个人最佳。收藏和个人最佳保存在当前浏览器。曲库包含 19 首入门、17 首进阶和
14 首挑战。可按歌名或曲风搜索，也可按难度或收藏筛选。

## 画面和评分怎么对应

- [舞谱](src/tracks.json)记录每首曲子的实测速度、起拍偏移、结束拍和动作短句。
  [动作系统](src/dance.ts)生成 31 种目标姿态（含镜像），同一份姿态驱动
  [领舞和提示图](src/coach.ts)以及[评分器](src/score.ts)。以音乐播放时间为准。
- 每拍在目标前后 340 毫秒内取最高分的一帧。左右臂各 30 分，左右腿各 15 分，
  躯干 10 分。四肢比较关节方向与弯曲，躯干比较倾角。出框或被遮挡的部位不得分。
- 单拍得分为部位分之和乘以节拍系数和动作变化系数，最后取整。节拍允许自然反应时间。
  变化系数比较与上一拍相比向新姿态移动的幅度，过滤小幅抖动。缺帧按零分处理。
- 90、74、52 分对应 PERFECT、GREAT、GOOD 的下限。GOOD 以上累积连击。
  全曲分数为单拍平均分乘以 100，满分 10,000。连击只做反馈。

## 摄像头和配对

[MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/web_js)
和[人脸检测器](https://ai.google.dev/edge/mediapipe/solutions/vision/face_detector/web_js)
在浏览器 Worker 中运行。动作识别就绪后就可以开始，无需等待人脸模型加载。
人脸检测只提示入镜和大致朝向，不识别身份，不影响得分。
摄像头无需麦克风。视频帧在拍摄设备处理，游戏不向服务器上传或保存视频。

手机与大屏通过 WebRTC 数据通道直连，默认只传关节点、入镜状态、延迟和控制指令。
手机端主动开启大屏预览后，准备、跟跳和暂停时会直传低分辨率镜像到已配对的大屏。
画面使用独立通道，拥堵时跳过预览帧。大屏隐藏小窗后暂停发送画面，显示时恢复。
在手机上关闭共享后，大屏无法自行重新开启。本曲结束会关闭摄像头和共享。
[配对接口](api/pair.ts)仅交换建立连接所需的 SDP，使用
[Vercel Runtime Cache](https://vercel.com/docs/runtime-cache) 暂存 120 秒。
连接使用 STUN，没有 TURN 中继。若网络隔离了设备，请换用允许设备互通的 Wi-Fi，
刷新二维码再试。掉线时游戏暂停，结算时摄像头关闭。

## 本地开发与验证

使用 Node.js 22.18 或兼容版本、npm 和现代浏览器。首次启动和构建时会下载并校验
Google 模型文件。摄像头需要 HTTPS 或 localhost。手机扫码请使用部署后的 HTTPS
地址，手机上的 localhost 无法指向电脑。

```sh
npm ci
npm run dev
```

```sh
npm run build
npm test
E2E_CATALOG=1 E2E_FULL=1 E2E_MOTION=1 npm run e2e
E2E_URL=https://dance-with-me-v2.vercel.app E2E_CATALOG=1 E2E_FULL=1 npm run e2e
```

- 单元测试覆盖 50 首曲子的 3,428 个目标，检查画面、评分、静止、延迟、抖动和配对。
- 浏览器测试需要 FFmpeg 和 Chrome。没有安装 Chrome 时可运行
  `npx playwright install chromium`。测试使用 Google 的 MediaPipe 示例图像作摄像头输入，
  在独立浏览器上下文验证手机与大屏的通信。模拟测试无法替代真机或真人实测。
- `E2E_CATALOG=1` 逐首解码封面并播放试听。`E2E_FULL=1` 原速播完整首模拟局。
  `E2E_MOTION=1` 在本地生成动画视频流，通过视觉模型测完整首歌，包含举手开场。
- 音乐分析可用 `~/lab/.venv/bin/python scripts/measure.py recording.wav:112`。
  输入为原始 WAV 和预估 BPM，依赖 NumPy、SciPy 和 SoundFile。
  [短句脚本](scripts/routines.py)提供第 2 到 50 首的编排，运行游戏直接读取舞谱。

## 资源与部署

器乐由 Sound 生成，分轨试听和测量后转为 MP3，播放时按整曲响度调节增益。
未使用第三方商业录音，未核实这些生成曲目属于公版或 CC0。
[曲目封面和舞台](public/art)来自 ImageGen，领舞由 Canvas 2D 实时绘制。
[软件与字体许可](https://dance-with-me-v2.vercel.app/vision/credits.txt)随构建发布。

Vercel 使用单独的 `dance-with-me-v2` 项目，在本目录执行以下命令。
`.studio/` 的原始音频和本地测试素材不会进入部署。

```sh
vercel link --yes --project dance-with-me-v2
vercel deploy --prod --yes
```
