import argparse
import json
from pathlib import Path
import random

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter


def main():
    parser=argparse.ArgumentParser()
    root=Path(__file__).resolve().parents[1]
    parser.add_argument("--output",type=Path,default=root/"Data/Images/Demo")
    args=parser.parse_args()
    folder=args.output.resolve()
    if folder.exists() and any(folder.iterdir()):
        raise RuntimeError("Der Demo-Ordner ist nicht leer. Bitte einen neuen Ordner waehlen.")
    folder.mkdir(parents=True,exist_ok=True)
    randomizer=random.Random(42)
    colors=[("#e53935","rot"),("#1e70d1","blau"),("#2c9b4b","grün"),("#edce20","gelb")]
    train,validation=[],[]
    for i in range(80):
        image=QImage(256,256,QImage.Format.Format_RGB888)
        image.fill(QColor("white"))
        painter=QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        color,stem=colors[i%4]
        shape=(i//4)%3
        width=randomizer.randint(90,160)
        height=width if shape!=2 else randomizer.randint(55,85)
        left=randomizer.randint(20,256-width-20)
        top=randomizer.randint(20,256-height-20)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(color))
        rectangle=QRectF(left,top,width,height)
        if shape==0: painter.drawEllipse(rectangle)
        else: painter.drawRect(rectangle)
        painter.end()
        name=f"bild-{i:03d}.png"
        image.save(str(folder/name))
        noun=("Kreis","Quadrat","Rechteck")[shape]
        caption=f"Ein {stem}{'er' if shape==0 else 'es'} {noun} auf weißem Hintergrund."
        example=dict(image=name,question="Was ist auf dem Bild zu sehen?",answer=caption)
        (validation if i%5==0 else train).append(example)
    for name,rows in (("training.jsonl",train),("validation.jsonl",validation)):
        (folder/name).write_text("\n".join(json.dumps(row,ensure_ascii=False) for row in rows)+"\n")
    print("Demo erstellt:",folder)
    print("Training:",len(train),"Validierung:",len(validation))


if __name__=="__main__":
    main()
