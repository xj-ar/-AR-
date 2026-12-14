#!/usr/bin/env bash
# 把最新版站点从 GitHub Pages 拉到 /var/www/xj-ar（阿里云 ECS 上跑）
# 用法： curl -fsS https://xj-ar.github.io/-AR-/assets/update.sh | bash
set -e
B="https://xj-ar.github.io/-AR-"
D="/var/www/xj-ar"

cd "$D"

# 页面与数据
for f in scan.html data.js data.json speed.html; do
  curl -fsS "$B/$f" -o "$f" || echo "FAIL $f"
done

# 20 支背景视频
for n in $(seq -w 2 21); do
  curl -fsS "$B/assets/bg/$n.mp4" -o "assets/bg/$n.mp4" || echo "FAIL bg/$n.mp4"
done

# 海报（跟着视频一起重生成的）
for n in $(seq -w 2 21); do
  curl -fsS "$B/assets/poster/$n.jpg" -o "assets/poster/$n.jpg" || echo "FAIL poster/$n.jpg"
done

# 21 段朗读
mkdir -p assets/voice
for n in $(seq -w 1 21); do
  curl -fsS "$B/assets/voice/$n.mp3" -o "assets/voice/$n.mp3" || echo "FAIL voice/$n.mp3"
done

echo "更新完成"
ls -l scan.html
du -sh assets/bg assets/voice 2>/dev/null
