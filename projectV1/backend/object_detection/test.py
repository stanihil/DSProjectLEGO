from ultralytics import YOLO
from PIL import Image

model = YOLO("/Users/stanleyspahiu/Semester 7/DSProjectLEGO/projectV1/backend/models/yolo26s_obj_det_1stRun/weights/best.pt")
model_cls = YOLO("/Users/stanleyspahiu/Semester 7/DSProjectLEGO/projectV1/classification/runs/yolo26s_cls_1stRun-5/weights/best.pt")

results1 =model("/Users/stanleyspahiu/Downloads/IMG_3405.HEIC")
results2 =model_cls("/Users/stanleyspahiu/Semester 7/DSProjectLEGO/.datasets/Legosteine_comp/3710/IMG_3179_comp.jpg")


a1 = results1[0].plot(
    line_width=2,
    font_size=4
)


Image.fromarray(a1[...,::-1]).save("bild1.jpg")
top1_index = results2[0].probs.top1
top1_conf = results2[0].probs.top1conf
print(results2[0].names[top1_index], float(top1_conf))

