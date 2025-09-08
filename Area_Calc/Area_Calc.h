#pragma once

#include <QtWidgets/QWidget>
#include "ui_Area_Calc.h"
#include "core.hpp"
#include"highgui.hpp"
#include <algorithm>
#include <opencv2/opencv.hpp>
#include"MyDL_SemSeg_Multi.h"
#include <windows.h>

using namespace std;
using namespace cv;

class Area_Calc : public QWidget
{
	Q_OBJECT

public:
	Area_Calc(QWidget *parent = Q_NULLPTR);


private slots:


	//void load_Panel_Value();
	void on_pushButton_AI_Area_clicked();
	void on_pushButton_clear_clicked();

	
	int remove_Edge();

	int get_valid_black_count(int i, int offset, int TH);


private:
	cv::Mat image, display_image;
	cv::Mat temp_image;
	cv::Mat out_image, src1;
	cv::Mat gray_image, bond;
	cv::Mat dst, edge, gray, g_grayImage, bin, bin1, bin2;

	QImage img;
	QImage imgScaled;
	std::string name;



private:
	Ui::Area_CalcClass ui;
};
