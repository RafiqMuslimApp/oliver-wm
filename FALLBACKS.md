# مسارات إزالة العلامة — مرتبة بالسرعة والجودة

كل السطور مقاسة على 1280x720، فيديو 38 ثانية (1139 فريم)، على CPU بلا GPU.

| # | المسار | السرعة | الجودة | التكلفة/الحصة | الحالة |
|---|--------|--------|--------|----------------|--------|
| 1 | CloudConvert API | ~10 ث | ممتازة (delogo سحابي) | 10 فيديو/يوم | شغال |
| 2 | ApyHub API | ~20 ث | ممتازة | 2 فيديو/شهر متبقي | شغال |
| 3 | GitHub: track.py (تتبّع قالب) | 16 ث | جيدة (حشو Telea) | بلا حد | شغال |
| 4 | GitHub: auto-static (كشف تلقائي) | 24-28 ث | جيدة | بلا حد | شغال |
| 5 | GitHub: delogo (زاوية ثابتة) | ~7 ث | مقبولة | بلا حد | شغال |

## موديلات مقيّمة ومرفوضة (تحتاج GPU)

- ProPainter (ICCV 2023): GPU، والمؤلف شال أمثلة إزالة العلامة.
- DeMark-World: YOLO + BF16 على Ampere+، GPU.
- cleanplate: ComfyUI + SAM 3.1 + MiniMax-Remover + ProPainter، كارت CUDA واحد. أوزان غير تجارية (CC-BY-NC / S-Lab). ريبو جديد (0 نجمة).
- alpha-aware-watermark: **جُرّب فعليًا على CPU** — 107 ثانية لفيديو 4 ثواني (27x أبطأ من الزمن الحقيقي)، والعلامة ما اتشالتش والصورة اتظلمت. بيحتاج ProPainter إجباريًا للبكسلات غير المؤكدة.
- video-subtitle-remover (14k نجمة): STTN/LAMA، GPU عمليًا.
- LTX2.3-ICEdit: موديل DiT كبير، GPU ثقيل.
- WatermarkOut (MI-GAN): ONNX في المتصفح، صور وفيديو قصير، مش خادم.
- videoclean (HF): CPU، OpenCV Telea + كشف PP-OCRv5. نفس فكرة track.py بس أبطأ وأقل دقة في التتبّع.
- m3at/video-watermark-removal: MIT، علامة ثابتة فقط، أضعف من auto-static عندنا.
- videowipe: GPL، كشف + مراجعة يدوية.
- VideoWatermarkerRemover: اختيار يدوي للمنطقة، مش أتمتة.

## القوالب
templates/tiktok_oliver.png — علامة تيك توك. الباقي بيتغطى بالكشف التلقائي (auto-static) للعلامات الثابتة، والقوالب لازمة بس للعلامات المتحركة من منصات تانية.
