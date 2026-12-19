# Warp Cam

กล้องเอฟเฟกต์สำหรับประชุมออนไลน์: เอา**นิ้วชี้กับนิ้วกลางแตะหน้าผาก** แล้วตัวคุณจะวาร์ปหายไปจากกล้อง แตะอีกครั้งเพื่อวาร์ปกลับ

โปรแกรมนี้ (เรียกว่า **webcam**) รับภาพจากกล้องจริง ใส่เอฟเฟกต์ แล้วส่งออกเป็นกล้องเสมือน
ให้โปรแกรมประชุม (Google Meet, Discord, Zoom ฯลฯ) เลือกใช้แทนกล้องจริง

| OS | กล้องที่เลือกในโปรแกรมประชุม | สถานะ |
|---|---|---|
| Linux | **Warp Cam** (v4l2loopback) | ✅ ทดสอบแล้วกับ Meet บน Chrome / Zen และ Discord |
| Windows | **OBS Virtual Camera** (ต้องติดตั้ง OBS) | ⚠️ ยังไม่ได้ทดสอบบนเครื่องจริง |
| macOS | **OBS Virtual Camera** (ต้องติดตั้ง OBS) | ⚠️ ยังไม่ได้ทดสอบบนเครื่องจริง |

## โครงสร้างโฟลเดอร์

| โฟลเดอร์ | หน้าที่ |
|---|---|
| `core/` | แกนกลางที่ใช้ร่วมกันทุก OS: กล้องจริง, แยกคนออกจากฉาก, ตรวจท่าทาง, ถ่ายพื้นหลัง, หน้าต่าง webcam |
| `effects/` | เอฟเฟกต์ (ตอนนี้มีวาร์ปตัวเดียว) |
| `linux/` | ตัวรันและกล้องเสมือนของ Linux + สคริปต์ติดตั้ง |
| `windows/` | ตัวรันของ Windows (ส่งภาพผ่าน OBS) |
| `mac/` | ตัวรันของ macOS (ส่งภาพผ่าน OBS) |

## สิ่งที่ต้องมี (ทุก OS)

- กล้องเว็บแคม
- Python **3.12** (MediaPipe เวอร์ชันที่ใช้ยังไม่รองรับ 3.13 ขึ้นไป)
- ครั้งแรกต้องต่อเน็ต: ติดตั้งไลบรารี (~1GB) และ webcam จะดาวน์โหลดโมเดล MediaPipe (~8MB) เข้า `models/` เอง

ติดตั้งไลบรารี Python ด้วย [uv](https://docs.astral.sh/uv/) (คำสั่งเดียวกันทุก OS รันในโฟลเดอร์โปรเจกต์):

```bash
uv venv -p 3.12 .venv
```

```bash
uv pip install -r requirements.txt
```

---

## Linux

### 1. ติดตั้งกล้องเสมือน (ทำครั้งเดียว ต้องใช้ sudo)

**Arch / Manjaro / Omarchy:**

```bash
./linux/setup_vcam.sh
```

**Ubuntu / Debian** (`setup_vcam.sh` ยังรองรับแค่ Arch ให้ทำเองตามนี้):

```bash
sudo apt install v4l2loopback-dkms v4l2loopback-utils
echo "v4l2loopback" | sudo tee /etc/modules-load.d/v4l2loopback.conf
echo 'options v4l2loopback devices=1 video_nr=10 card_label="Warp Cam" exclusive_caps=1' | sudo tee /etc/modprobe.d/v4l2loopback.conf
sudo modprobe v4l2loopback
```

### 2. เปิด webcam

```bash
.venv/bin/python linux/run.py
```

เพิ่มเข้าเมนูแอป (ไม่บังคับ): `./linux/install_app.sh` แล้วเปิดจากเมนูโดยพิมพ์ "Warp Cam"

ในโปรแกรมประชุมเลือกกล้อง **Warp Cam**

---

## Windows

### 1. ติดตั้ง OBS (ทำครั้งเดียว)

1. ดาวน์โหลดและติดตั้ง [OBS Studio](https://obsproject.com) (ฟรี)
2. เปิด OBS กด **Start Virtual Camera** หนึ่งครั้ง แล้วกด **Stop Virtual Camera** และปิด OBS

ขั้นที่ 2 ทำให้ Windows รู้จักกล้อง "OBS Virtual Camera" หลังจากนั้นไม่ต้องเปิด OBS อีก

### 2. เปิด webcam

```bash
.venv\Scripts\python windows\run.py
```

ในโปรแกรมประชุมเลือกกล้อง **OBS Virtual Camera**

ถ้าเปิดกล้องผิดตัว (เช่น เครื่องมีหลายกล้อง) ลองเพิ่ม `--camera 1`

---

## macOS

### 1. ติดตั้ง OBS (ทำครั้งเดียว)

1. ดาวน์โหลดและติดตั้ง [OBS Studio](https://obsproject.com) (ฟรี)
2. เปิด OBS กด **Start Virtual Camera** หนึ่งครั้ง (macOS อาจให้กดอนุญาต system extension ใน System Settings) แล้วกด Stop และปิด OBS

### 2. เปิด webcam

```bash
.venv/bin/python mac/run.py
```

ครั้งแรก macOS จะถามสิทธิ์ใช้กล้องให้ Terminal ให้กด **อนุญาต**
ถ้าเผลอกดปฏิเสธ: System Settings → Privacy & Security → Camera → เปิดให้ Terminal แล้วเปิด webcam ใหม่

ในโปรแกรมประชุมเลือกกล้อง **OBS Virtual Camera**

---

## วิธีใช้ (ทุก OS)

1. เปิด webcam ตามคำสั่งของ OS ด้านบน
2. กด **ถ่ายพื้นหลังใหม่ (B)** แล้วเดินออกจากกล้องภายใน 3 วินาที ภาพนี้จะถูกใช้แทนตัวคุณตอนวาร์ปหาย (ถ่ายครั้งเดียวก็พอ ระบบจำไว้ให้)
3. ในโปรแกรมประชุมเลือกกล้องตามตารางด้านบน (Linux: Warp Cam / Windows, Mac: OBS Virtual Camera)
4. แตะหน้าผากด้วยนิ้วชี้กับนิ้วกลางค้างไว้ครู่หนึ่ง เพื่อวาร์ปหาย / วาร์ปกลับ

### สถานะในหน้าต่าง webcam

| ป้าย | ความหมาย |
|---|---|
| **พร้อม · รอ** | (Linux) ยังไม่มีโปรแกรมประชุมเปิด Warp Cam กล้องจริงปิดอยู่ โปรแกรมอื่นใช้กล้องจริงได้ |
| **● LIVE** | เปิดกล้องจริงและส่งภาพพร้อมเอฟเฟกต์ออกกล้องเสมือนอยู่ (Linux: เลิกใช้ 3 วินาทีจะกลับไปรอเอง / Windows, Mac: เปิดค้างตลอดที่ webcam เปิด) |
| **พรีวิวเท่านั้น** | ยังเปิดกล้องเสมือนไม่ได้ ดูวิธีแก้ในกล่องข้อความสีส้ม |
| **กล้องไม่ว่าง** | มีโปรแกรมอื่นใช้กล้องจริงอยู่ ปิดโปรแกรมนั้นแล้ว webcam จะลองใหม่เอง |

### ปุ่มลัด

| ปุ่ม | ทำอะไร |
|---|---|
| `W` | วาร์ปหาย / วาร์ปกลับ (ใช้แทนท่ามือได้) |
| `B` | ถ่ายพื้นหลังใหม่ |
| `M` | กลับซ้าย-ขวาในพรีวิว (ไม่มีผลกับภาพที่คนในประชุมเห็น) |
| `D` | แสดงจุดตรวจจับหน้าผากและนิ้ว |

## แก้ปัญหา

**Linux: Zen / Firefox / Discord ไม่เห็นกล้อง Warp Cam**
webcam แก้ให้เองตอนเปิด (เสียงอาจสะดุดแป๊บเดียวครั้งแรกหลังเปิดเครื่อง) ถ้ายังไม่เห็น ให้เปิด webcam ค้างไว้ แล้วรัน:

```bash
systemctl --user restart wireplumber
```

จากนั้นรีเฟรชหน้าเว็บ หรือปิด-เปิดโปรแกรมประชุมใหม่

**Discord บนเว็บ / Meet เห็นแค่กล้อง "Default" พรีวิวว่าง**
เบราว์เซอร์ยังไม่ได้อนุญาตให้เว็บนั้นใช้กล้อง (ถ้าไม่อนุญาต เบราว์เซอร์จะไม่บอกรายชื่อกล้อง) ใน Chrome เปิด
`chrome://settings/content/siteDetails?site=https://discord.com` ตั้ง Camera เป็น **Allow** แล้วรีโหลดหน้า (`Ctrl+R`)

**Linux: ไม่มีกล้อง Warp Cam เลยแม้แต่ใน Chrome**
ยังไม่ได้ติดตั้งกล้องเสมือน หรือโมดูลไม่ได้โหลด ทำขั้นตอน "ติดตั้งกล้องเสมือน" อีกครั้ง

**Windows / Mac: ขึ้น "ยังเปิดกล้องเสมือนของ OBS ไม่ได้"**
ยังไม่ได้ติดตั้ง OBS หรือยังไม่เคยกด Start Virtual Camera ใน OBS ทำขั้นตอน "ติดตั้ง OBS" แล้วเปิด webcam ใหม่
ถ้า OBS เปิดอยู่และกด Start Virtual Camera ค้างไว้ ให้กด Stop ก่อน (ใช้กล้องเสมือนพร้อมกันได้ทีละโปรแกรม)

**วาร์ปไม่ติด / วาร์ปเองบ่อย**
ห้องควรมีแสงพอ และให้เห็นหน้ากับมือชัด เปิดจุดตรวจจับด้วยปุ่ม `D` เพื่อดูว่าระบบเห็นหน้าผากและนิ้วไหม

## สำหรับผู้พัฒนา

| ไฟล์ | หน้าที่ |
|---|---|
| `core/pipeline.py` | กล้องจริง → แยกคนออกจากฉาก → ตรวจท่าทาง → พื้นหลัง → เรียกเอฟเฟกต์ |
| `core/gui.py` | หน้าต่าง webcam (PySide6) ใช้ร่วมทุก OS |
| `core/backend.py` | interface ของส่วนเฉพาะ OS + ตัวส่งภาพเข้า OBS (Windows/Mac) |
| `core/bench.py` | วัด fps / ความลื่น: `.venv/bin/python core/bench.py --headless 60 --auto-warp` |
| `effects/warp.py` | เอฟเฟกต์วาร์ป |
| `<os>/backend.py` | ส่วนเฉพาะ OS: วิธีเปิดกล้องจริง, กล้องเสมือน, ตรวจว่าใครใช้กล้อง |
| `<os>/run.py` | ตัวรัน webcam ของ OS นั้น |
| `linux/service.py`, `linux/viewer.py`, `linux/install_service.sh` | โหมดรันเบื้องหลังแบบ systemd service (ทางเลือก) |
| `CLAUDE.md` | เอกสารโปรเจกต์: สถานะ, ปัญหา, roadmap, แผนทดสอบ |
