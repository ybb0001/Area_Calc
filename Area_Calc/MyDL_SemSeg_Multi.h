#pragma once
#include<iostream>
#include<iomanip>
#include<fstream>
#include<afx.h>
#include<io.h>
//#include<windows.h>
#include<timeapi.h>
#include<vector>
#include<unordered_set>
#include<map>
#include<string>
#include<tuple>
#include<stack>
#include<queue>
#include<chrono>
#include<thread>
#include<future>
#include<functional>
#include "core.hpp"
#include"highgui.hpp"
#include <algorithm>
#include <opencv2/opencv.hpp>

//onnx-cpu
#include <onnxruntime_cxx_api.h>
#pragma comment(lib,"onnxruntime.lib")
#pragma comment(lib,"onnxruntime_providers_shared.lib")

class MyDL_SemSeg_Multi {
public:
	MyDL_SemSeg_Multi();
	virtual ~MyDL_SemSeg_Multi();

	/**
	 * @brief 加载模型并初始化模型
	 * @param [in] model_path						模型文件路径（model.onnx）
	 * @param [in] intra_op_threads			使用线程数
	 * @param [in] use_gpu							是否使用 GPU
	 * @param [in] callback_log					设置打印 log 函数，默认为 nullptr
	 * @return 0												成功
	 * @return -1												失败
	*/
	int InitModel(std::wstring model_path, int intra_op_threads = -1, bool use_gpu = false, std::function<void(std::wstring)> callback_log = nullptr);
	/**
	 * @brief 初始化赋值
	 * @param [in] img									用于检测的图（Type：CV_8UC1 or CV_8UC3）
	 * @param [in] debug_folder_path		输出 Debug 用图片及数据的文件夹，默认为 空
	 * @param [in] save_debug						是否输出过程 Debug 用图片及数据，默认为 false
	 * @return 0												成功
	 * @return -1												失败
	*/
	int InitTest(cv::Mat& img, std::wstring debug_folder_path = _T(""), bool save_debug = false);

	/**
	 * @brief Prism Bond 覆盖率测量（for Honor ZhangHeng 棱镜拆解拍摄图像）
	 * @param [out] coverage						覆盖率
	 * @return 0												成功
	 * @return -1												失败
	*/
	int ProcessPrismBondDetection(double& coverage);

	/**
	 * @brief 获取检测结果标识图片
	 * @param [out] marked_img					用于接收结果标识图片
	 * @return void
	*/
	void GetMarkedImage(cv::Mat& marked_img);

private:

	//通用
	void printLog(std::wstring log);

	Ort::Session* p_session_;
	Ort::Env* p_env_;	// env 不能是局部变量...
	std::vector<std::string> input_node_names_;
	std::vector<std::vector<int64_t>> input_node_shapes_;
	std::vector<std::string> output_node_names_;
	std::vector<std::vector<int64_t>> output_node_shapes_;

	cv::Mat img_3ch_;
	int img_width_;
	int img_height_;

	cv::Mat marked_img_;

	std::function<void(std::wstring)> callback_log_;
	std::wstring debug_folder_path_;
	bool save_debug_;

};