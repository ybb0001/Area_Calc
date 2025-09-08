#include"MyDL_SemSeg_Multi.h"

using namespace std;
using namespace cv;

void ResizeImgToModelInputSize(const cv::Mat& src_img, cv::Mat& resized_img, int input_width, int input_height,
	double* scale, int* left_padding, int* right_padding, int* top_padding, int* down_padding) {

	int src_width = src_img.cols;
	int src_height = src_img.rows;

	resized_img = src_img.clone();

	if (src_width == input_width && src_height == input_height) {
		if (scale) *scale = 1.0;
		if (left_padding) *left_padding = 0;
		if (right_padding) *right_padding = 0;
		if (top_padding) *top_padding = 0;
		if (down_padding) *down_padding = 0;
		return;
	}

	double temp_scale = 1.0;
	int temp_left_padding = 0;
	int temp_right_padding = 0;
	int temp_top_padding = 0;
	int temp_down_padding = 0;
	if (src_width != input_width && src_height != input_height) {
		if ((double)src_width / (double)src_height > (double)input_width / (double)input_height) {
			temp_scale = (double)input_width / (double)src_width;
			cv::resize(resized_img, resized_img, cv::Size(input_width, (double)src_height * temp_scale + 0.5));
			temp_top_padding = (input_height - resized_img.rows) / 2;
			temp_down_padding = input_height - resized_img.rows - temp_top_padding;
			cv::copyMakeBorder(resized_img, resized_img, temp_top_padding, temp_down_padding, 0, 0, cv::BORDER_CONSTANT, 0);
		}
		else if ((double)src_width / (double)src_height < (double)input_width / (double)input_height) {
			temp_scale = (double)input_height / (double)src_height;
			cv::resize(resized_img, resized_img, cv::Size((double)src_width * temp_scale + 0.5, input_height));
			temp_left_padding = (input_width - resized_img.cols) / 2;
			temp_right_padding = input_width - resized_img.cols - temp_left_padding;
			cv::copyMakeBorder(resized_img, resized_img, 0, 0, temp_left_padding, temp_right_padding, cv::BORDER_CONSTANT, 0);
		}
		else {
			temp_scale = (double)input_width / (double)src_width;
			cv::resize(resized_img, resized_img, cv::Size(input_width, input_height));
		}
	}

	if (scale) *scale = temp_scale;
	if (left_padding) *left_padding = temp_left_padding;
	if (right_padding) *right_padding = temp_right_padding;
	if (top_padding) *top_padding = temp_top_padding;
	if (down_padding) *down_padding = temp_down_padding;

	return;
}

void RestoreModelOutputToImgSize(const cv::Mat& src_output, cv::Mat& restored_output, int img_width, int img_height,
	int left_crop, int right_crop, int top_crop, int down_crop) {

	int src_width = src_output.cols;
	int src_height = src_output.rows;

	restored_output = src_output.clone();

	if (src_width == img_width &&
		src_height == img_height) {
		return;
	}

	if (left_crop != 0 || right_crop != 0 ||
		top_crop != 0 || down_crop != 0) {
		int crop_width = src_width - left_crop - right_crop;
		int crop_height = src_height - top_crop - down_crop;
		if (crop_width <= 0 || crop_height <= 0) {
			restored_output.release();
			return;
		}
		cv::Rect crop_roi = cv::Rect(left_crop, top_crop, crop_width, crop_height);
		restored_output = restored_output(crop_roi).clone();
	}

	if (restored_output.cols != img_width ||
		restored_output.rows != img_height) {
		cv::resize(restored_output, restored_output, cv::Size(img_width, img_height));
	}

	return;
}

cv::Mat ArgMax(const cv::Mat& prob_tensor) {

	if (prob_tensor.empty() || prob_tensor.type() != CV_32FC(prob_tensor.channels()))
		return cv::Mat();

	int channels = prob_tensor.channels();
	cv::Mat idx_map(prob_tensor.rows, prob_tensor.cols, CV_8UC1);

	for (int r = 0; r < prob_tensor.rows; ++r) {
		const float* prob_ptr = prob_tensor.ptr<float>(r);
		uchar* idx_ptr = idx_map.ptr<uchar>(r);
		for (int c = 0; c < prob_tensor.cols; ++c) {
			float max_prob = prob_ptr[c * channels];
			uchar max_idx = 0;
			// 遍历所有类别通道，寻找最大概率索引
			for (int ch = 1; ch < channels; ++ch) {
				if (prob_ptr[c * channels + ch] > max_prob) {
					max_prob = prob_ptr[c * channels + ch];
					max_idx = ch;
				}
			}
			idx_ptr[c] = max_idx; // 记录当前像素的类别索引
		}
	}

	return idx_map;
}

MyDL_SemSeg_Multi::MyDL_SemSeg_Multi() {

	img_width_ = 0;
	img_height_ = 0;

	p_session_ = nullptr;
	p_env_ = nullptr;

	callback_log_ = nullptr;
	debug_folder_path_ = _T("");
	save_debug_ = false;
}

MyDL_SemSeg_Multi::~MyDL_SemSeg_Multi() {

	if (p_session_) {
		delete p_session_;
		p_session_ = nullptr;
	}
	if (p_env_) {
		delete p_env_;
		p_env_ = nullptr;
	}
	if (!img_3ch_.empty()) {
		img_3ch_.release();
	}
	if (!marked_img_.empty()) {
		marked_img_.release();
	}
}

int MyDL_SemSeg_Multi::InitModel(std::wstring model_path, int intra_op_threads, bool use_gpu, std::function<void(std::wstring)> callback_log) {

	bool b_result = 0;

	callback_log_ = callback_log;

	if (p_env_) {
		delete p_env_;
		p_env_ = nullptr;
	}
	p_env_ = new Ort::Env(ORT_LOGGING_LEVEL_FATAL, "ONNX_C_API");
	Ort::SessionOptions session_options;
	if (intra_op_threads > 0) {
		session_options.SetIntraOpNumThreads(intra_op_threads);
	}
	session_options.SetGraphOptimizationLevel(ORT_ENABLE_EXTENDED);

	if (use_gpu) {
		//获取所有的支持设备列表CPU/GPU
		auto providers = Ort::GetAvailableProviders();
		//看看有没有CUDA支持列表
		auto cuda_available = std::find(providers.begin(), providers.end(), "CUDAExecutionProvider");

		if (cuda_available != providers.end()) {
			OrtCUDAProviderOptions cuda_options;
			cuda_options.device_id = 0;
			session_options.AppendExecutionProvider_CUDA(cuda_options);
		} else {
			use_gpu = false;
			printLog(_T("No CUDA execution provider available, change to CPU"));
		}
	}

	if (p_session_) {
		delete p_session_;
		p_session_ = nullptr;
	}
	p_session_ = new Ort::Session(*p_env_, model_path.c_str(), session_options);
	if (!p_session_) {
		printLog(_T("Ort Session constructer error"));
		return -1;
	}

	Ort::AllocatorWithDefaultOptions allocator;
	size_t num_input_nodes = p_session_->GetInputCount();
	size_t num_output_nodes = p_session_->GetOutputCount();

	input_node_names_.clear();
	input_node_shapes_.clear();
	output_node_names_.clear();
	output_node_shapes_.clear();

	for (int i = 0; i < num_input_nodes; i++) {
		auto input_name = p_session_->GetInputNameAllocated(i, allocator);
		input_node_names_.push_back(input_name.get());
		auto input_shape_info = p_session_->GetInputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape(); //shape (batch_num, height, width, channels)
		std::vector<int64_t> shape;
		int batch_num = input_shape_info[0];
		shape.push_back(batch_num);
		int h = input_shape_info[1];
		shape.push_back(h);
		int w = input_shape_info[2];
		shape.push_back(w);
		int ch = input_shape_info[3];
		shape.push_back(ch);
		input_node_shapes_.push_back(shape);
	}
	for (int i = 0; i < num_output_nodes; i++) {
		auto output_name = p_session_->GetOutputNameAllocated(i, allocator);
		output_node_names_.push_back(output_name.get());
		auto output_shape_info = p_session_->GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape(); //shape (batch_num, height, width, channels)
		std::vector<int64_t> shape;
		int batch_num = output_shape_info[0];
		shape.push_back(batch_num);
		int h = output_shape_info[1];
		shape.push_back(h);
		int w = output_shape_info[2];
		shape.push_back(w);
		int ch = output_shape_info[3];
		shape.push_back(ch);
		output_node_shapes_.push_back(shape);
	}

	if (use_gpu) {
		//warm up - 提前触发 cuda 上下文初始化和内核编译
		cv::Mat dummy_input_float = cv::Mat::zeros(cv::Size(input_node_shapes_[0][2], input_node_shapes_[0][1]), CV_32FC(input_node_shapes_[0][3]));
		float* p_input = (float*)dummy_input_float.ptr<cv::Vec3f>();

		auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
		Ort::Value input_tensor = Ort::Value::CreateTensor<float>(memory_info, p_input,
			input_node_shapes_[0][2] * input_node_shapes_[0][1] * input_node_shapes_[0][3],
			input_node_shapes_[0].data(), input_node_shapes_[0].size());

		std::vector<Ort::Value> ort_inputs;
		ort_inputs.push_back(std::move(input_tensor));

		std::vector<const char*> char_input_node_names;
		std::vector<const char*> char_output_node_names;
		for (int i = 0; i < input_node_names_.size(); i++) {
			char_input_node_names.push_back(input_node_names_[i].c_str());
		}
		for (int i = 0; i < output_node_names_.size(); i++) {
			char_output_node_names.push_back(output_node_names_[i].c_str());
		}
		p_session_->Run(Ort::RunOptions{ nullptr }, char_input_node_names.data(), ort_inputs.data(), ort_inputs.size(),
			char_output_node_names.data(), char_output_node_names.size());
	}

	return 0;
}

int MyDL_SemSeg_Multi::InitTest(cv::Mat& img, std::wstring debug_folder_path, bool save_debug) {

	debug_folder_path_ = debug_folder_path;
	save_debug_ = save_debug;

	if (save_debug_) {
		if (_taccess(debug_folder_path_.c_str(), 0) == -1) {
			if (!CreateDirectory(debug_folder_path_.c_str(), NULL)) {
				printLog(_T("Failed to generate SEM_AI_Segmentation Debug Folder"));
				return -1;
			}
		}
	}

	if (img.type() != CV_8UC1 && img.type() != CV_8UC3) {
		printLog(_T("Image Type error"));
		return -1;
	}

	if (!img_3ch_.empty()) {
		img_3ch_.release();
	}
	if (img.type() == CV_8UC1) {
		img_3ch_ = cv::Mat::zeros(img.size(), CV_8UC3);
		cv::cvtColor(img, img_3ch_, CV_GRAY2RGB);
	} else {
		img_3ch_ = img.clone();
	}
	img_width_ = img_3ch_.cols;
	img_height_ = img_3ch_.rows;

	if (!marked_img_.empty()) {
		marked_img_.release();
	}
	marked_img_ = img_3ch_.clone();

	return 0;
}


std::string wstring2string(std::wstring wstr)
{
	std::string result;
	//获取缓冲区大小，并申请空间，缓冲区大小事按字节计算的  
	int len = WideCharToMultiByte(CP_ACP, 0, wstr.c_str(), wstr.size(), NULL, 0, NULL, NULL);
	char* buffer = new char[len + 1];
	//宽字节编码转换成多字节编码  
	WideCharToMultiByte(CP_ACP, 0, wstr.c_str(), wstr.size(), buffer, len, NULL, NULL);
	buffer[len] = '\0';
	//删除缓冲区并返回值  
	result.append(buffer);
	delete[] buffer;
	return result;
}

int MyDL_SemSeg_Multi::ProcessPrismBondDetection(double& coverage) {

	if (!p_env_ || !p_session_) {
		printLog(_T("Model not initialized"));
		return -1;
	}
	if (img_3ch_.empty()) {
		printLog(_T("Empty Image"));
		return -1;
	}

	//1. 推理部分

	std::vector<Ort::Value> ort_inputs;

	cv::Mat inferencing_img;
	double scale = 1.0;
	int left_padding = 0;
	int right_padding = 0;
	int top_padding = 0;
	int down_padding = 0;
	ResizeImgToModelInputSize(img_3ch_, inferencing_img, input_node_shapes_[0][2], input_node_shapes_[0][1],
		&scale, &left_padding, &right_padding, &top_padding, &down_padding);

		//Inferencing
	cv::Mat input_float;
	inferencing_img.convertTo(input_float, CV_32FC(input_node_shapes_[0][3]));
	input_float /= 255.0;
	float* p_input = (float*)input_float.ptr<cv::Vec3f>();

	auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
	Ort::Value input_tensor = Ort::Value::CreateTensor<float>(memory_info, p_input,
		input_node_shapes_[0][2] * input_node_shapes_[0][1] * input_node_shapes_[0][3],
		input_node_shapes_[0].data(), input_node_shapes_[0].size());

	ort_inputs.push_back(std::move(input_tensor));

	std::vector<const char*> char_input_node_names;
	std::vector<const char*> char_output_node_names;
	for (int i = 0; i < input_node_names_.size(); i++) {
		char_input_node_names.push_back(input_node_names_[i].c_str());
	}
	for (int i = 0; i < output_node_names_.size(); i++) {
		char_output_node_names.push_back(output_node_names_[i].c_str());
	}
	std::vector<Ort::Value> ort_outputs = p_session_->Run(Ort::RunOptions{ nullptr }, char_input_node_names.data(), ort_inputs.data(), ort_inputs.size(),
		char_output_node_names.data(), char_output_node_names.size());

		//Get Result
	float* p_output = new float[output_node_shapes_[0][2] * output_node_shapes_[0][1] * output_node_shapes_[0][3]];
	memcpy(p_output, ort_outputs[0].GetTensorMutableData<float>(), output_node_shapes_[0][2] * output_node_shapes_[0][1] * output_node_shapes_[0][3] * sizeof(float));
	cv::Mat output_float = cv::Mat(cv::Size(output_node_shapes_[0][2], output_node_shapes_[0][1]), CV_32FC(output_node_shapes_[0][3]), p_output).clone();
	delete[] p_output;
	RestoreModelOutputToImgSize(output_float, output_float, img_width_, img_height_,
		left_padding, right_padding, top_padding, down_padding);

	cv::Mat idx_map = ArgMax(output_float);
	if (idx_map.empty()) {
		printLog(_T("Failed to get Idx Map"));
		return -1;
	}
	int num_classes = output_node_shapes_[0][3];
	std::vector<cv::Mat> pred_masks;
	for (int i = 0; i < num_classes; i++) {
		cv::Mat cur_mask = (idx_map == i);
		pred_masks.push_back(cur_mask);
		if (save_debug_) {
			//SaveBmpImg(debug_folder_path_, _T("0_Seg_Mask_") + std::to_wstring(i), pred_masks[i], pred_masks[i].cols, pred_masks[i].rows);
			string str = wstring2string(debug_folder_path_) + "\\0_Seg_Mask_" + std::to_string(i)+".bmp";
			cv::imwrite(str, pred_masks[i]);
		}
	}

	//if (save_debug_) {
	//	std::vector<cv::Mat> score_images;
	//	cv::split(output_float, score_images);
	//	for (int i = 0; i < score_images.size(); i++) {
	//		cv::normalize(score_images[i], score_images[i], 0, 255, cv::NORM_MINMAX);
	//		score_images[i].convertTo(score_images[i], CV_8UC1);
	//		cv::Mat pseudo_color_img;
	//		cv::applyColorMap(score_images[i], pseudo_color_img, cv::COLORMAP_JET);
	//		//SaveBmpImg(debug_folder_path_, _T("1_Seg_ScoreMap_") + std::to_wstring(i), pseudo_color_img, pseudo_color_img.cols, pseudo_color_img.rows);
	//		string str = wstring2string(debug_folder_path_) + "\\1_Seg_ScoreMap_" + std::to_string(i) + ".bmp";
	//		cv::imwrite(str, pseudo_color_img);

	//	}
	//}


	//2.标记 - 语义分割结果
	for (int i = 0; i < num_classes - 1; i++) {
		for (int y = 0; y < marked_img_.rows; y++) {
			for (int x = 0; x < marked_img_.cols; x++) {
				if (pred_masks[i].at<uchar>(y, x)) {
					int img_b = marked_img_.at<cv::Vec3b>(y, x)[0];
					int img_g = marked_img_.at<cv::Vec3b>(y, x)[1];
					int img_r = marked_img_.at<cv::Vec3b>(y, x)[2];
					int color_b = 0;
					int color_g = 0;
					int color_r = 0;
					double weight = 0.0;

					if (i == 0) {
						color_b = 0;
						color_g = 255;
						color_r = 0;
						weight = 0.3;
					}
					else if (i == 1) {
						color_b = 0;
						color_g = 255;
						color_r = 255;
						weight = 0.3;
					}
					
					marked_img_.at<cv::Vec3b>(y, x)[0] = std::min((int)(img_b * (1.0 - weight) + color_b * weight), 255);
					marked_img_.at<cv::Vec3b>(y, x)[1] = std::min((int)(img_g * (1.0 - weight) + color_g * weight), 255);
					marked_img_.at<cv::Vec3b>(y, x)[2] = std::min((int)(img_r * (1.0 - weight) + color_r * weight), 255);
				}
			}
		}
	}
	
	double bond_size = cv::countNonZero(pred_masks[0]);
	double prism_size = cv::countNonZero(pred_masks[1]) + cv::countNonZero(pred_masks[0]);
	coverage = bond_size / prism_size;

	return 0;
}

void MyDL_SemSeg_Multi::GetMarkedImage(cv::Mat& marked_img) {

	if (!marked_img.empty()) {
		marked_img.release();
	}
	marked_img = marked_img_.clone();

	return;
}

void MyDL_SemSeg_Multi::printLog(std::wstring log) {

	if (callback_log_) {
		callback_log_(log);
	}

	return;
}

