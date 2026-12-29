# 实验数据

## 合成图像

合成背景由 `scene.py` 生成。10000 至 10511 用于训练，20000 至 20127 用于验证，30000 至 30255 用于合成测试。三组不共享底图。随机源为 NumPy default_rng。附加掩膜的随机种子为背景种子加 70000。图像编号从 0 开始，形状按编号除以 4 的余数顺序循环，为竖条、横条、方块、斜条。

## 公开图像

10 张测试图像来自 [scikit-image 0.25.2](https://pypi.org/project/scikit-image/0.25.2/) 官方发行包 skimage/data 目录。仓库保存实验实际使用的 128 × 128 RGB 输入，以 PNG 无损存储。作者和授权说明依据 [该版本的数据说明源码](https://github.com/scikit-image/scikit-image/blob/v0.25.2/skimage/data/_fetchers.py) 和 [项目数据文档](https://scikit-image.org/docs/0.25.x/api/skimage.data.html)。

|编号|文件|作者或资料来源|上游标注|
|---|---|---|---|
|000–003|astronaut.png|NASA，Eileen Collins 肖像，NASA Great Images|公有领域|
|004–007|brick.png|CC0Textures，Bricks25|CC0|
|008–011|camera.png|Lav Varshney|CC0|
|012–015|chelsea.png|Stefan van der Walt|CC0|
|016–019|clock_motion.png|Stefan van der Walt|公有领域|
|020–023|coffee.png|Rachel Michetti，Pikolo Espresso Bar|CC0|
|024–027|grass.png|linolafett，Grass 01|CC0|
|028–031|gravel.png|CC0Textures，Gravel04|CC0|
|032–035|text.png|[Wikipedia，Corner.png](https://en.wikipedia.org/wiki/File:Corner.png)|公有领域|
|036–039|rocket.png|[SpaceX，DSCOVR 发射](https://www.flickr.com/photos/spacexphotos/16511594820/)，上游文件 rocket.jpg|公有领域|

图像预处理采用 Pillow 的 ImageOps.fit，先转换为 RGB，再用 Lanczos 插值按比例缩放并居中裁剪。每张图在相同的中心位置分别叠加四种掩膜。计算置信区间时，先对同一张图的四次结果取平均，再按原图重采样。

遮挡由程序添加，未遮挡图像仅用于测试评分。
