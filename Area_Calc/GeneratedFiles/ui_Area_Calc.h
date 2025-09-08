/********************************************************************************
** Form generated from reading UI file 'Area_Calc.ui'
**
** Created by: Qt User Interface Compiler version 5.7.0
**
** WARNING! All changes made in this file will be lost when recompiling UI file!
********************************************************************************/

#ifndef UI_AREA_CALC_H
#define UI_AREA_CALC_H

#include <QtCore/QVariant>
#include <QtWidgets/QAction>
#include <QtWidgets/QApplication>
#include <QtWidgets/QButtonGroup>
#include <QtWidgets/QCheckBox>
#include <QtWidgets/QHeaderView>
#include <QtWidgets/QLabel>
#include <QtWidgets/QPushButton>
#include <QtWidgets/QTextBrowser>
#include <QtWidgets/QWidget>

QT_BEGIN_NAMESPACE

class Ui_Area_CalcClass
{
public:
    QPushButton *pushButton_clear;
    QLabel *label_2;
    QLabel *label_show_image;
    QPushButton *pushButton_AI_Area;
    QTextBrowser *log;
    QCheckBox *checkBox_ROI;

    void setupUi(QWidget *Area_CalcClass)
    {
        if (Area_CalcClass->objectName().isEmpty())
            Area_CalcClass->setObjectName(QStringLiteral("Area_CalcClass"));
        Area_CalcClass->resize(655, 575);
        pushButton_clear = new QPushButton(Area_CalcClass);
        pushButton_clear->setObjectName(QStringLiteral("pushButton_clear"));
        pushButton_clear->setGeometry(QRect(520, 530, 50, 30));
        pushButton_clear->setCheckable(false);
        label_2 = new QLabel(Area_CalcClass);
        label_2->setObjectName(QStringLiteral("label_2"));
        label_2->setGeometry(QRect(390, 560, 260, 16));
        label_show_image = new QLabel(Area_CalcClass);
        label_show_image->setObjectName(QStringLiteral("label_show_image"));
        label_show_image->setGeometry(QRect(10, 10, 640, 480));
        pushButton_AI_Area = new QPushButton(Area_CalcClass);
        pushButton_AI_Area->setObjectName(QStringLiteral("pushButton_AI_Area"));
        pushButton_AI_Area->setGeometry(QRect(570, 500, 81, 30));
        pushButton_AI_Area->setCheckable(false);
        log = new QTextBrowser(Area_CalcClass);
        log->setObjectName(QStringLiteral("log"));
        log->setGeometry(QRect(299, 500, 270, 60));
        checkBox_ROI = new QCheckBox(Area_CalcClass);
        checkBox_ROI->setObjectName(QStringLiteral("checkBox_ROI"));
        checkBox_ROI->setGeometry(QRect(590, 540, 41, 16));
        log->raise();
        pushButton_clear->raise();
        label_2->raise();
        label_show_image->raise();
        pushButton_AI_Area->raise();
        checkBox_ROI->raise();

        retranslateUi(Area_CalcClass);

        QMetaObject::connectSlotsByName(Area_CalcClass);
    } // setupUi

    void retranslateUi(QWidget *Area_CalcClass)
    {
        Area_CalcClass->setWindowTitle(QApplication::translate("Area_CalcClass", "Area_Calc_250908", 0));
        pushButton_clear->setText(QApplication::translate("Area_CalcClass", "Clear", 0));
        label_2->setText(QApplication::translate("Area_CalcClass", "Powered by songye.guo@samsung.com", 0));
        label_show_image->setText(QApplication::translate("Area_CalcClass", "ShowImage", 0));
        pushButton_AI_Area->setText(QApplication::translate("Area_CalcClass", "AI_Area", 0));
        checkBox_ROI->setText(QApplication::translate("Area_CalcClass", "ROI", 0));
    } // retranslateUi

};

namespace Ui {
    class Area_CalcClass: public Ui_Area_CalcClass {};
} // namespace Ui

QT_END_NAMESPACE

#endif // UI_AREA_CALC_H
