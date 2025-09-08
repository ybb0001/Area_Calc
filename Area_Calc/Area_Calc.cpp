#include "Area_Calc.h"
#include <QString>
#include <QFileDialog>
#include <QMessageBox>
//#include "minwindef.h"
#include <QTextCodec>
#include <afx.h>
#include<fstream> 

#ifdef DEBUG
#define dbug_test
#endif

int WIDTH1 = 4208, HEIGHT1 = 3120;
float offset = 1.0;

typedef struct {
	int x, y;
	float tilt, edge;
}Corner_Center;

typedef struct {
	int x1, y1, x2, y2, x_diff, y_diff;
	float tilt, edge;
}Rect_Vec;
Rect_Vec rectVec[4];

typedef struct {
	int valid_Point = 0;
	float theta, rho, v;
	Point pt1, pt2;
}Line_Data;


Line_Data Line_All[200], Line_Valid[100], Line_Rect[4];
Vector<Line_Data> Line_Tri;
int Min_X = 99999999, Max_X = 0, Min_Y = 99999999, Max_Y = 0, Rect_Dia, mRoi_cnt = 0;

MyDL_SemSeg_Multi SemSeg;

Corner_Center Rect4[4] = { 0 }, vec[4] = { 0 }, Rect_Center = { 0 };
//ofstream fout(".\\DB_Area_Calc_Data.txt");

Area_Calc::Area_Calc(QWidget *parent)
	: QWidget(parent)
{
	ui.setupUi(this);

	int ret = SemSeg.InitModel(_T("model.onnx"));
	if (ret) {	
		ui.log->insertPlainText("Model load 'model.onnx' Fail");
	}

}

float Min(int x, int y) {
	return x < y ? x : y;
}

BOOL Line_Rect_Compare(Line_Data &a, Line_Data &b) {
	return a.valid_Point > b.valid_Point;
}

Point get_intersection(Point p1, Point p2, Point q1, Point q2) {

	float A1 = p2.y - p1.y;
	float B1 = p1.x - p2.x;
	float C1 = p2.x*p1.y - p1.x*p2.y;
	float A2 = q2.y - q1.y;
	float B2 = q1.x - q2.x;
	float C2 = q2.x*q1.y - q1.x*q2.y;

	Point p;
	p.y = cvRound((C1*A2 - C2*A1) / (A1*B2 - A2*B1));
	p.x = cvRound((C2*B1 - C1*B2) / (A1*B2 - A2*B1));

	return p;
}

int Area_Calc::remove_Edge() {

	int cnt = 0;
	for (int i = 0; i < bin.rows; i++) {
		uchar* inData = bin.ptr<uchar>(i);
		for (int j = 0; j < bin.cols; j++) {

			float a = (Rect4[1].x - Rect4[0].x)*(i - Rect4[0].y) - (Rect4[1].y - Rect4[0].y)*(j - Rect4[0].x);
			float b = (Rect4[2].x - Rect4[1].x)*(i - Rect4[1].y) - (Rect4[2].y - Rect4[1].y)*(j - Rect4[1].x);
			float c = (Rect4[0].x - Rect4[2].x)*(i - Rect4[2].y) - (Rect4[0].y - Rect4[2].y)*(j - Rect4[2].x);
			if ((a > 0 && b > 0 && c > 0) || (a < 0 && b < 0 && c < 0)) {
				cnt++;
				if (inData[j] <24)inData[j] = 0;
			}
			else {
				inData[j] = 230;
				dst.at<Vec3b>(i, j) = Vec3b(255, 255, 255);
			}
		}
	}
	return cnt;
}



int Area_Calc::get_valid_black_count(int i, int offset, int TH) {

	double a = cos(Line_Tri[i].theta), b = sin(Line_Tri[i].theta);
	double x0 = a*(Line_Tri[i].rho + offset), y0 = b*(Line_Tri[i].rho + offset);
	int s1 = -5000;
	int s2 = 5000;
	if (b != 0) {
		s1 = cvRound((x0) / b);
		s2 = cvRound((x0 - image.cols) / b);
	}
	int bc = 0;
	if (s1 > s2)swap(s1, s2);
	if (s1 < -5000)s1 = -5000;
	if (s2 > 5000)s2 = 5000;
	Point p;

	int min_X = 99999999, max_X = 0, min_Y = 99999999, max_Y = 0;
	for (int m = 0; m < 3; m++) {
		if (min_X > Rect4[m].x)min_X = Rect4[m].x;
		if (min_Y > Rect4[m].y)min_Y = Rect4[m].y;
		if (max_X < Rect4[m].x)max_X = Rect4[m].x;
		if (max_Y < Rect4[m].y)max_Y = Rect4[m].y;
	}

	for (int k = s1; k < s2; k++) {
		p.x = cvRound(x0 + k * (-b));
		if (p.x <min_X || p.x >max_X)continue;
		if (p.x < 10)continue;
		if (p.x > image.cols - 11)continue;

		p.y = cvRound(y0 + k * (a));
		if (p.y < 10)continue;
		if (p.y > image.rows - 11)continue;
		if (p.y <min_Y || p.y >max_Y)continue;

		bool ok = false;
		for (int a = -1; a < 2; a += 2)
			for (int b = -1; b < 2; b += 2) {
				Vec3b vc = image.at<Vec3b>(p.y + a, p.x + b);
				if (vc.val[0] < TH&&vc.val[1] > TH + 16 && vc.val[2] > TH + 16) {
					ok = true;
					break;
				}
			}
		if (ok)bc++;
	}
	return bc;
}

struct MouseEventParam {
	cv::Point cur_pos;

	cv::Size ori_img_size;
	cv::Rect zoom_in;
	double max_zoom_in_ratio;
	cv::Point move_ori_pos;
	bool need_update;

	std::pair<cv::Point, cv::Point> roi;
	std::vector<cv::Point> polygon;
	cv::Point point;

	MouseEventParam(int img_width, int img_height) {
		cur_pos.x = 0;
		cur_pos.y = 0;

		ori_img_size.width = img_width;
		ori_img_size.height = img_height;
		zoom_in.x = 0;
		zoom_in.y = 0;
		zoom_in.width = img_width;
		zoom_in.height = img_height;
		max_zoom_in_ratio = 16;
		move_ori_pos.x = -1;
		move_ori_pos.y = -1;
		need_update = false;

		roi.first.x = -1;
		roi.first.y = -1;
		roi.second.x = -1;
		roi.second.y = -1;
		point.x = -1;
		point.y = -1;
	}
};

void mouseEvent_Common(int event, int x, int y, int flag, void* params) {

	MouseEventParam* ptr = (MouseEventParam*)params;

	ptr->cur_pos.x = x;
	ptr->cur_pos.y = y;

	//if (event == CV_EVENT_MOUSEWHEEL) {
	//	int value = cv::getMouseWheelDelta(flag);
	//	if (value > 0) {
	//		if (ptr->ori_img_size.width / ptr->zoom_in.width >= ptr->max_zoom_in_ratio ||
	//			ptr->ori_img_size.height / ptr->zoom_in.height >= ptr->max_zoom_in_ratio) {
	//			return;
	//		}
	//		ptr->zoom_in.width /= 2;
	//		ptr->zoom_in.height /= 2;
	//	}
	//	else if (value < 0) {
	//		ptr->zoom_in.width *= 2;
	//		ptr->zoom_in.height *= 2;
	//	}

	//	if (ptr->zoom_in.width > ptr->ori_img_size.width || ptr->zoom_in.height > ptr->ori_img_size.height) {
	//		ptr->zoom_in.width = ptr->ori_img_size.width;
	//		ptr->zoom_in.height = ptr->ori_img_size.height;
	//	}

	//	ptr->zoom_in.x = x - ptr->zoom_in.width / 2;
	//	ptr->zoom_in.y = y - ptr->zoom_in.height / 2;

	//	if (ptr->zoom_in.x < 0) {
	//		ptr->zoom_in.x = 0;
	//	}
	//	if (ptr->zoom_in.y < 0) {
	//		ptr->zoom_in.y = 0;
	//	}
	//	if (ptr->zoom_in.x + ptr->zoom_in.width > ptr->ori_img_size.width) {
	//		ptr->zoom_in.x -= ptr->zoom_in.x + ptr->zoom_in.width - ptr->ori_img_size.width;
	//	}
	//	if (ptr->zoom_in.y + ptr->zoom_in.height > ptr->ori_img_size.height) {
	//		ptr->zoom_in.y -= ptr->zoom_in.y + ptr->zoom_in.height - ptr->ori_img_size.height;
	//	}

	//	ptr->need_update = true;
	//}

	if (event == CV_EVENT_MBUTTONDOWN) {
		ptr->move_ori_pos.x = x;
		ptr->move_ori_pos.y = y;

		ptr->need_update = true;
	}
	if (event == CV_EVENT_MBUTTONUP) {
		ptr->move_ori_pos.x = -1;
		ptr->move_ori_pos.y = -1;

		ptr->need_update = true;
	}
	if (flag == CV_EVENT_FLAG_MBUTTON) {
		ptr->zoom_in.x += ptr->move_ori_pos.x - x;
		ptr->zoom_in.y += ptr->move_ori_pos.y - y;

		if (ptr->zoom_in.x < 0) {
			ptr->zoom_in.x = 0;
		}
		if (ptr->zoom_in.y < 0) {
			ptr->zoom_in.y = 0;
		}
		if (ptr->zoom_in.x + ptr->zoom_in.width > ptr->ori_img_size.width) {
			ptr->zoom_in.x -= ptr->zoom_in.x + ptr->zoom_in.width - ptr->ori_img_size.width;
		}
		if (ptr->zoom_in.y + ptr->zoom_in.height > ptr->ori_img_size.height) {
			ptr->zoom_in.y -= ptr->zoom_in.y + ptr->zoom_in.height - ptr->ori_img_size.height;
		}

		ptr->need_update = true;
	}

	return;
}

void mouseEvent_SelectPolygon(int event, int x, int y, int flag, void* params) {

	MouseEventParam* ptr = (MouseEventParam*)params;

	x += ptr->zoom_in.x;
	y += ptr->zoom_in.y;

	if (event == CV_EVENT_LBUTTONDOWN) {
		ptr->polygon.push_back(cv::Point(x, y));

		ptr->need_update = true;
	}

	mouseEvent_Common(event, x, y, flag, params);

	return;
}

int GetIrregularPolygonRoiFromImg(cv::Mat img, cv::Mat& mask, cv::Rect& roi_box, bool adaptive_show_size, double show_resize_ratio_img, double show_resize_ratio_roi) {

	mask.release();
	bool selected = false;
	MouseEventParam event_param(img.cols, img.rows);

	cv::Mat mark_img;
	if (img.type() == CV_8UC1) {
		mark_img = cv::Mat::zeros(img.size(), CV_8UC3);
		cv::cvtColor(img, mark_img, CV_GRAY2RGB);
	}
	else if (img.type() == CV_8UC3) {
		mark_img = img.clone();
	}
	else {
		std::wcout << L"Invalid Image Type!" << std::endl;
		return -1;
	}

	if (adaptive_show_size) {
		int win_width = GetSystemMetrics(SM_CXSCREEN);
		int win_height = GetSystemMetrics(SM_CYSCREEN);
		show_resize_ratio_img = min((double)win_width * 0.8 / (double)mark_img.cols,
			(double)win_height * 0.8 / (double)mark_img.rows);
	}

	cv::namedWindow("ROI select(Press Esc to close window)", CV_WINDOW_NORMAL | CV_WINDOW_KEEPRATIO);
	cv::resizeWindow("ROI select(Press Esc to close window)", mark_img.cols * show_resize_ratio_img, mark_img.rows * show_resize_ratio_img);
	cv::imshow("ROI select(Press Esc to close window)", mark_img);
	cv::waitKey(100);

	int key_value;
	while (true) {
		key_value = cv::waitKey(1);
		if (key_value == 27) break;	//"ESC"ASCII = 27
		if (key_value == 13) {
			selected = true;
		}
		if (key_value == 8) {
			if (selected == true) {
				std::wcout << L"\t- Delete Polygon, re-select" << std::endl;
				event_param.polygon.clear();
				selected = false;
			}
			else {
				if (event_param.polygon.size()) {
					std::wcout << L"\t- Delete Point-" << event_param.polygon.size() - 1 << L", re-select" << std::endl;
					event_param.polygon.pop_back();
				}
				else {
					std::wcout << L"\t- No Point selected" << std::endl;
				}
			}
		}

		cv::setMouseCallback("ROI select(Press Esc to close window)", mouseEvent_SelectPolygon, &event_param);

		cv::Mat local_img = mark_img.clone();

		int line_width = (double)event_param.zoom_in.width / 100.0 + 0.5;
		line_width = line_width < 5 ? 5 : line_width;
		double text_size = (double)event_param.zoom_in.width / 1000.0 + 0.5;
		text_size = text_size < 1.0 ? 1.0 : text_size;
		int text_width = (double)event_param.zoom_in.width / 1000.0 + 0.5;
		text_width = text_width < 1 ? 1 : text_width;
		for (int pt_cnt = 0; pt_cnt < event_param.polygon.size(); pt_cnt++) {
			cv::Point text_position(event_param.polygon[pt_cnt].x + 5, event_param.polygon[pt_cnt].y);
			cv::line(local_img, event_param.polygon[pt_cnt], event_param.polygon[pt_cnt], cv::Scalar(0, 255, 0), line_width);
			cv::putText(local_img, std::to_string(pt_cnt), text_position, CV_FONT_HERSHEY_SIMPLEX, text_size, cv::Scalar(255, 255, 0), text_width);
		}
		event_param.need_update = false;

		if (selected == false) {
			if (event_param.polygon.size() > 0) {
				int line_width = (double)event_param.zoom_in.width / 500.0 + 0.5;
				line_width = line_width < 1 ? 1 : line_width;
				cv::line(local_img, event_param.cur_pos, event_param.polygon[0], cv::Scalar(0, 0, 255), line_width);
				for (int pt_cnt = 1; pt_cnt < event_param.polygon.size(); pt_cnt++) {
					cv::line(local_img, event_param.polygon[pt_cnt - 1], event_param.polygon[pt_cnt], cv::Scalar(0, 0, 255), line_width);
				}
				if (event_param.polygon.size() > 1) {
					cv::line(local_img, event_param.polygon.back(), event_param.cur_pos, cv::Scalar(0, 0, 255), line_width);
				}
			}
		}
		else {
			if (event_param.polygon.size() > 1) {
				int line_width = (double)event_param.zoom_in.width / 500.0 + 0.5;
				line_width = line_width < 1 ? 1 : line_width;
				for (int pt_cnt = 1; pt_cnt < event_param.polygon.size(); pt_cnt++) {
					cv::line(local_img, event_param.polygon[pt_cnt - 1], event_param.polygon[pt_cnt], cv::Scalar(0, 0, 255), line_width);
				}
				if (event_param.polygon.size() > 2) {
					cv::line(local_img, event_param.polygon.back(), event_param.polygon[0], cv::Scalar(0, 0, 255), line_width);
				}
			}
		}

		cv::imshow("ROI select(Press Esc to close window)", local_img(event_param.zoom_in));
	}
	cv::destroyWindow("ROI select(Press Esc to close window)");

	if (event_param.polygon.size() < 3) {
		std::wcout << L"\t- ROI select failed!" << std::endl;
		return -1;
	}

	mask = cv::Mat::zeros(img.size(), CV_8UC1);
	std::vector<std::vector<cv::Point>> temp_polygons;
	temp_polygons.push_back(event_param.polygon);
	cv::fillPoly(mask, temp_polygons, 255);
	cv::Mat img_masked = cv::Mat(img.size(), img.type(), cv::Scalar(0, 0, 0));
	img.copyTo(img_masked, mask);

	cv::Rect box;
	int min_x = img_masked.cols - 1;
	int min_y = img_masked.rows - 1;
	int max_x = 0;
	int max_y = 0;
	for (int i = 0; i < event_param.polygon.size(); i++) {
		min_x = min(event_param.polygon[i].x, min_x);
		min_y = min(event_param.polygon[i].y, min_y);
		max_x = max(event_param.polygon[i].x, max_x);
		max_y = max(event_param.polygon[i].y, max_y);
	}
	box.x = min_x;
	box.y = min_y;
	box.width = max_x - min_x + 1;
	box.height = max_y - min_y + 1;

	std::wcout << L"\t- ROI Position X: " << box.x << std::endl;
	std::wcout << L"\t- ROI Position Y: " << box.y << std::endl;
	std::wcout << L"\t- ROI Width: " << box.width << std::endl;
	std::wcout << L"\t- ROI Height: " << box.height << std::endl;

	roi_box = box;

	if (box.width <= 0 || box.height <= 0) {
		std::wcout << L"\t- ROI select failed!" << std::endl;
		return -1;
	}

	cv::Mat roi_img = img_masked(box).clone();
	//ShowRoiImage(roi_img, _T("ROI(Press Esc to close window)"), adaptive_show_size, show_resize_ratio_roi);

	return 0;
}

void Area_Calc::on_pushButton_AI_Area_clicked() {
	ui.log->setText("");

	QString qs_name = QFileDialog::getOpenFileName(this, tr("Open Image"), "", tr("Image File(*.bmp *.jpg *.jpeg *.png *.pbm *.pgm *.ppm)"));
	QTextCodec *code = QTextCodec::codecForName("gb18030");
	name = code->fromUnicode(qs_name).data();

	Mat dstImage;//目标图
	Mat normImage;//归一化后的图
	Mat scaledImage;//线性变换后的八位无符号整型的图

	if (name.length() < 2) return;
	src1 = imread(name);
	Mat mask;
	Rect roi_box;
	if (ui.checkBox_ROI->isChecked()) {	
		GetIrregularPolygonRoiFromImg(src1, mask, roi_box,true,800,600);
		//imwrite("mask.bmp", mask);
		for (int i = 0; i < src1.rows; i++) {
			uchar* inData = mask.ptr<uchar>(i);
			Vec3b* inData2 = src1.ptr<Vec3b>(i);

			for (int j = 0; j < src1.cols; j++) {
				if (inData[j] == 0) {
					inData2[j][0] = inData2[j][1] = inData2[j][2] = 0;
				}
			}
		}
	}
#ifdef dbug_test
	imwrite("src1.bmp", src1);
#endif

	SemSeg.InitTest(src1, _T(".\\Images"), true);
	double coverage = 0;
	SemSeg.ProcessPrismBondDetection(coverage);
	SemSeg.GetMarkedImage(image);
#ifdef dbug_test
	imwrite("result.bmp", image);
#endif
	//image = imread(name);
	dst = image.clone();
	src1 = image.clone();
	bin = imread(".\\Images\\0_Seg_Mask_2.bmp");
	cvtColor(bin, bin, CV_BGR2GRAY);

	bond = imread(".\\Images\\0_Seg_Mask_0.bmp");
	cvtColor(bond, bond, CV_BGR2GRAY);

	gray = imread(".\\Images\\0_Seg_Mask_1.bmp");
	cvtColor(gray, gray, CV_BGR2GRAY);

#ifdef dbug_test
	imwrite(" bin.bmp", gray);
#endif
	int noBond = 0, nBcnt = 0;
	for (int i = 0; i < src1.rows; i++) {
		uchar* inData = gray.ptr<uchar>(i);
		for (int j = 0; j < src1.cols; j++) {
			if (inData[j] == 255) {
				Vec3b vc = src1.at<Vec3b>(i, j);
				noBond += vc.val[0];
				nBcnt++;
			}
		}
	}
	noBond /= nBcnt;
	noBond += 8;

	Canny(bin, edge, 3, 9, 3);

#ifdef dbug_test
	imwrite("edge.bmp ", edge);
#endif
	Line_Data max_Line;
	max_Line.valid_Point = 0;
	//【3】进行霍夫线变换
	vector<Vec2f> lines;//定义一个矢量结构lines用于存放得到的线段矢量集合

	int Valid_TH = 64, n = 0, ret = 0;
	HoughLines(edge, lines, 1, CV_PI / 180, Valid_TH, 0, 0);

	Line_Tri.clear();
	memset(Line_All, 0, sizeof(Line_Rect));
	memset(Line_Valid, 0, sizeof(Line_Valid));
	memset(Line_Rect, 0, sizeof(Line_Rect));
	memset(Rect4, 0, sizeof(Rect4));
	Line_Data tri_angle[3] = {};

	int Half_Width = bin.cols / 2, Half_Height = bin.rows / 2;
	//【4】依次在图中绘制出每条线段
	for (size_t i = 0; i < lines.size(); i++)
	{
		Line_All[i].rho = lines[i][0], Line_All[i].theta = lines[i][1];
		Point p;
		double a = cos(Line_All[i].theta), b = sin(Line_All[i].theta);
		double x0 = a*Line_All[i].rho, y0 = b*Line_All[i].rho;

		int s1 = -5000;
		int s2 = 5000;
		if (b != 0) {
			s1 = cvRound((x0) / b);
			s2 = cvRound((x0 - image.cols) / b);
		}
		Line_All[i].valid_Point = 0;
		if (s1 > s2)swap(s1, s2);
		if (s1 < -5000)s1 = -5000;
		if (s2 > 5000)s2 = 5000;
		for (int k = s1; k < s2; k++) {
			p.x = cvRound(x0 + k * (-b));
			if (p.x < 10)continue;
			if (p.x > image.cols - 11)continue;

			p.y = cvRound(y0 + k * (a));
			if (p.y < 10)continue;
			if (p.y > image.rows - 11)continue;
			int ok = 0;
			for (int a = -1; a < 2; a += 2)
				for (int b = -1; b < 2; b += 2) {
					if (gray.at<uchar>(p.y + a, p.x + b) == 255) {
						ok ++;
					}
				}
			if (ok > 0 && ok < 4)Line_All[i].valid_Point++;
		}

		for (int a = 0; a < 3; a++) {
			if (Line_Tri.size() <= a) {
				if (Line_All[i].valid_Point > Valid_TH) {
					Line_Tri.push_back(Line_All[i]);
				}
				break;
			}
			else {
				if (abs(Line_Tri[a].theta - Line_All[i].theta) < 0.2) {
					if (Line_Tri[a].valid_Point < Line_All[i].valid_Point) {
						Line_Tri[a] = Line_All[i];
					}
					break;
				}
			}
		}

		for (int a = 0; a < Line_Tri.size(); a++) {
			tri_angle[a] = Line_Tri[a];
		}

		if (Line_All[i].valid_Point > (Valid_TH/2)) {
			Line_Valid[n++] = Line_All[i];
		}
		if (Line_All[i].valid_Point > max_Line.valid_Point) {
			max_Line = Line_All[i];
		}
	}

	if (Line_Tri.size() != 3) {
		ui.log->insertPlainText("Image Process NG");
		return;
	}
	sort(Line_Tri.begin(), Line_Tri.end(), Line_Rect_Compare);
	for (int a = 0; a < Line_Tri.size(); a++) {
		tri_angle[a] = Line_Tri[a];
	}
	for (int k = 1; k < 3; k++) {
		float angble_diff = abs(Line_Tri[0].theta - Line_Tri[k].theta) - (3.1416 / 4);
		if (angble_diff>0.5)angble_diff = abs(Line_Tri[0].theta - Line_Tri[k].theta) - (3.1416 / 2);
		for (int i = 0; i < n; i++)
			if (abs(Line_Valid[i].theta - Line_Tri[k].theta) < 0.1) {
				float diff = abs(Line_Tri[0].theta - Line_Valid[i].theta) - (3.1416 / 4);
				if (diff>0.5)diff = abs(Line_Tri[0].theta - Line_Valid[i].theta) - (3.1416 / 2);
				//if (abs(diff) < abs(angble_diff) && Line_Valid[i].valid_Point> Line_Tri[k].valid_Point*0.8) {
				if (Line_Valid[i].valid_Point/(abs(diff)+0.05) > Line_Tri[k].valid_Point/(abs(angble_diff)+0.05)) {
					Line_Tri[k] = Line_Valid[i];
				}
			}
	}
	for (int a = 0; a < Line_Tri.size(); a++) {
		tri_angle[a] = Line_Tri[a];
	}
	for (int i = 0; i < 3; i++) {
		double a = cos(Line_Tri[i].theta), b = sin(Line_Tri[i].theta);
		double x0 = a*Line_Tri[i].rho, y0 = b*Line_Tri[i].rho;
		Line_Tri[i].pt1.x = cvRound(x0 + 5000 * (-b));
		Line_Tri[i].pt1.y = cvRound(y0 + 5000 * (a));
		Line_Tri[i].pt2.x = cvRound(x0 - 5000 * (-b));
		Line_Tri[i].pt2.y = cvRound(y0 - 5000 * (a));
		line(image, Line_Tri[i].pt1, Line_Tri[i].pt2, Scalar(127 * i, 0, 127 * i), 1, CV_AA);
	}
#ifdef dbug_test
	imwrite("line1.bmp", image);
#endif
	for (int i = 0; i < 3; i++) {
		int j = (i + 1) % 3;
		Point p = get_intersection(Line_Tri[i].pt1, Line_Tri[i].pt2, Line_Tri[j].pt1, Line_Tri[j].pt2);
		//circle(src1, p, 10, Scalar(10, 10, 255), 2, 4, 0);
		Rect4[i].x = p.x;
		Rect4[i].y = p.y;
	}
	int line_len = sqrt(pow(Rect4[0].x - Rect4[2].x, 2) + pow(Rect4[0].y - Rect4[2].y, 2));
	int min_len = line_len / 10;
	for (int i = 0; i < 3; i++) {
		int biside = 0;
		int m = line_len / 40;
		int bc[150] = { 0 };
		if (biside == 0) {
			int max_blue = bc[m + 100] = get_valid_black_count(i, m, noBond);
			int min_blue = bc[m + 100];
			if (bc[m + 100] > min_len) {
				for (int n = m - 1; n > m - 20; n--) {
					bc[n + 100] = get_valid_black_count(i, n, noBond);
					if (bc[n + 100] > max_blue)max_blue = bc[n + 100];
					if (bc[n + 100] < min_blue)min_blue = bc[n + 100];

					if (bc[n + 100] < max_blue / 2 && bc[n + 100] < (line_len / 4)) {
						biside = n;
						break;
					}
					if (min_blue<max_blue*0.8&&bc[n + 100]>min_blue*1.2) {
						int x = n + 100 + 1;
						if (bc[x - 1] > bc[x] && bc[x + 1]>bc[x]) {
							biside = n + 1;
							break;
						}
					}
				}
			}
		}
		if (biside == 0) {
			memset(bc, 0, sizeof(bc));
			int max_blue = bc[m + 100] = get_valid_black_count(i, -1 * m, noBond);
			int min_blue = bc[m + 100];
			if (bc[m + 100] > min_len) {
				for (int n = -m + 1; n < -m + 20; n++) {
					bc[-n + 100] = get_valid_black_count(i, n, noBond);
					if (bc[-n + 100] > max_blue)max_blue = bc[-n + 100];
					if (bc[-n + 100] < min_blue)min_blue = bc[-n + 100];

					if (bc[-n + 100] < max_blue / 2 && bc[n + 100] < (line_len / 4)) {
						biside = n;
						break;
					}
					if (min_blue<max_blue*0.8&&bc[-n + 100]>min_blue*1.2) {
						int x = -n + 100 - 1;
						if (bc[x - 1] > bc[x] && bc[x + 1]>bc[x]) {
							biside = n - 1;
							break;
						}
					}
				}
			}
		}
#if 1
		if (biside > 0)biside = 1;
		if (biside < 0)biside = -1;

#endif
		Line_Tri[i].rho += biside;

	}

	for (int i = 0; i < 3; i++) {
		double a = cos(Line_Tri[i].theta), b = sin(Line_Tri[i].theta);
		double x0 = a*Line_Tri[i].rho, y0 = b*Line_Tri[i].rho;
		Line_Tri[i].pt1.x = cvRound(x0 + 5000 * (-b));
		Line_Tri[i].pt1.y = cvRound(y0 + 5000 * (a));
		Line_Tri[i].pt2.x = cvRound(x0 - 5000 * (-b));
		Line_Tri[i].pt2.y = cvRound(y0 - 5000 * (a));
		//line(image, Line_Tri[i].pt1, Line_Tri[i].pt2, Scalar(127 * i, 0, 127 * i), 1, CV_AA);
	}

	for (int i = 0; i < 3; i++) {
		int j = (i + 1) % 3;
		Point p = get_intersection(Line_Tri[i].pt1, Line_Tri[i].pt2, Line_Tri[j].pt1, Line_Tri[j].pt2);
		Rect4[i].x = p.x;
		Rect4[i].y = p.y;
	}

	line(image, Point(Rect4[0].x, Rect4[0].y), Point(Rect4[1].x, Rect4[1].y), Scalar(0, 255, 255), 1, CV_AA);
	line(image, Point(Rect4[1].x, Rect4[1].y), Point(Rect4[2].x, Rect4[2].y), Scalar(0, 255, 255), 1, CV_AA);
	line(image, Point(Rect4[2].x, Rect4[2].y), Point(Rect4[0].x, Rect4[0].y), Scalar(0, 255, 255), 1, CV_AA);
#ifdef dbug_test
	imwrite("line2.bmp", image);
#endif
	///////////////////////////////////////////////////////////////////////////
	int bg = remove_Edge();

	//line(dst, Point(Rect4[0].x, Rect4[0].y), Point(Rect4[1].x, Rect4[1].y), Scalar(255, 255, 255), 5, 8);
	//line(dst, Point(Rect4[1].x, Rect4[1].y), Point(Rect4[2].x, Rect4[2].y), Scalar(255, 255, 255), 5, 8);
	//line(dst, Point(Rect4[2].x, Rect4[2].y), Point(Rect4[0].x, Rect4[0].y), Scalar(255, 255, 255), 5, 8);

	//cvtColor(bin, dst, CV_GRAY2BGR);
#ifdef dbug_test
	imwrite("cutting.bmp", dst);
#endif
	int BG_Area = 0, bond_Area = 0, black_Area = 0;
	for (int i = 0; i < dst.rows; i++) {
		uchar* inData = gray.ptr<uchar>(i);
		uchar* inBd = bond.ptr<uchar>(i);
		for (int j = 0; j < dst.cols; j++) {

			Vec3b vc = dst.at<Vec3b>(i, j);
			float b = vc.val[0];
			float g = vc.val[1];
			float r = vc.val[2];
			if (b == 255 && r == 255 && g == 255) {
				BG_Area++;
			}
			else if (inData[j] == 255) {
				black_Area++;
			}
			else if (inBd[j] == 255) {
				bond_Area++;
			}
			else {
				int xxx = 0;
			}
		}
	}
	float tri_Area = black_Area+ bond_Area;
	float tri_Area2 = dst.rows * dst.cols - BG_Area;

	////////////////////////////////////////////
	float final_result = (float)bond_Area / tri_Area;
	float final_result2 = (float)bond_Area / tri_Area2;

	final_result *= offset;
	ui.log->insertPlainText("DB Coverage Rate: ");
	string s = to_string(final_result) + '\n';
	ui.log->insertPlainText(s.c_str());

	int x = 640, y = 480;
	if (image.cols * 3 > image.rows * 4)
		y = image.rows * 640 / image.cols;
	else x = image.cols * 480 / image.rows;

	cv::resize(dst, display_image, Size(x, y), 0, 0);
	imwrite("display.bmp", display_image);

	ui.label_show_image->setPixmap(QPixmap("./display.bmp"));

}

void Area_Calc::on_pushButton_clear_clicked()
{
	ui.log->setText("");
}