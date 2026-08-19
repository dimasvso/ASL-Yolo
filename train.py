from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO("last.pt")

    results = model.train(
        data='data.yaml',
        epochs=150,
        patience=30,
        batch=4,
        imgsz=640,
        device=0,
        workers=2,

        dropout=0.15,
        weight_decay=0.0005,

        mosaic=0.0,             
        mixup=0.0,              
        degrees=10.0,          
        scale=0.2,              
        perspective=0.0,                
        fliplr=0.5,       

        resume=True
    )