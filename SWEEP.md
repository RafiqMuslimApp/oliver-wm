# Sweep — GitHub / Hugging Face / PyPI

بحث بـ: video watermark removal · video inpainting watermark · delogo · video overlay removal · video logo removal

| الريبو | ترخيص | نجوم | GPU؟ | ملاحظة |
|---|---|---|---|---|
| D-Ogi/WatermarkRemover-AI | MIT | 2216 | لأ (Florence-2 + LaMa، تقيل على CPU) | صور |
| xuliang2024/video-watermark-remover | Apache-2.0 | 1096 | نعم عمليًا | فيديو، صيني |
| YaoFANGUK/video-subtitle-remover | Apache-2.0 | 14136 | نعم (STTN/LAMA) | نص/ترجمة |
| wernerturing/multi-delogo | GPL-3.0 | 376 | لأ (ffmpeg) | يكتشف لوجو **بيغيّر مكانه** — مرشح قوي |
| m3at/video-watermark-removal | MIT | 213 | لأ | علامة ثابتة، بسيط |
| linkedlist771/DeMark-World | MIT | 82 | نعم (BF16/Ampere+) | Sora وما شابه |
| KKenny0/videowipe | GPL-3.0 | 79 | نعم اختياري | مراجعة يدوية |
| JollyToday/GhostCut | ? | 67 | نعم | OCR + inpaint |
| IamRamgarhia/free-ai-watermark-remover (WatermarkOut) | MIT | 66 | لأ (ONNX في المتصفح) | صور/فيديو قصير |
| starhiking/delogo | ? | 57 | لأ | ffmpeg |
| QuantumWars/propainter-delogo | MIT | 12 | نعم | ProPainter |
| qilaidev/cleanplate | MIT (أوزان NC) | 0 | نعم (ComfyUI+SAM3.1) | جديد |
| sharkysan/alpha-aware-watermark | ? | — | نعم (ProPainter) | جُرّب: فشل على CPU |
| Purfview/InpaintDelogo | Unlicense | 102 | لأ (AviSynth) | ويندوز |
| stevenlearns/videoclean (HF) | GPL-3.0 كود / Apache-2.0 أوزان | — | لأ | Telea + PP-OCRv5 |

HF: موديلات الكشف (yolo11x_watermark_detection 2.3k تحميل، watermark-detectors) + Spaces (lama-video-watermark-remover، remove-ai-watermarks) — كلها تحتاج GPU أو Gradio على مساحة.
PyPI: مفيش باكدج جاهز لإزالة علامة فيديو؛ الموجود wrappers لـ ffmpeg delogo.

## الخلاصة
لا يوجد موديل CPU جديد يتفوق على اللي عندنا (تتبّع + auto-detect). المرشح الوحيد اللي يستحق تجربة: **multi-delogo** لأنه بيتعامل مع لوجو بيغيّر مكانه.
