#Iván Soler Sánchez 
#Miguel Ros Honda 
#Ignacio Belmar Estañ 
#Marta Peñalva Box 
#María Victoria Lanzeni Llop 
#Tornike Tabagari 


#ifndef __IMAGE__H__
#define __IMAGE__H__
#include <vector>
#include <memory>
#include <iostream>
#include "assert.h"
#include <string>
#include <future>
#include <algorithm>
#include <thread>

template <typename T> class Block;

template <typename T> class Image{
public:
  int width, height, channels;
  std::shared_ptr<T[]> matrix;
  void release();
  Image();
  Image(int width, int height, int channels);
  Image(const Image<T> &a);
  ~Image();
  Image<T> operator=(const Image<T>& other);
  Image<T> operator*(const Image<T>& other) const;
  Image<T> operator*(float scalar) const;
  Image<T> operator+(const Image<T>& other) const;
  Image<T> operator+(float scalar) const;
  Image<T> operator-(const Image<T>& other) const;
  Image<T> operator-(float scalar) const;
  T get(int row, int col, int channel) const;
  void set(int row, int col, int channel, T value);
  template <typename S> Image<S> convert() const;
  Image<T> to_grayscale() const;
  Image<T> abs() const;
  Image<float> normalized() const;
  Image<T> convolution(const Image<float> &kernel) const;
  std::vector<Block<T>> get_blocks(int block_size=8);
};

Image<unsigned char> load_from_file(const std::string &filename);
void save_to_file(const std::string &filename, const Image<unsigned char> &image, int quality=100);

template <typename T> class Block{
public:
	int i, j, size, depth, rowsize;
	Image<T> *matrix;
	T get_pixel(int row, int col, int channel) const;
	void set_pixel(int row, int col, int channel, T value);
};



template <class T> T Block<T>::get_pixel(int row, int col, int channel) const {
    assert(row>=0 && row<size && col>=0 && col<size);
    return matrix->get(row+j, col+i, channel);
}

template <class T> void Block<T>::set_pixel(int row, int col, int channel, T value) {
    assert(row>=0 && row<size && col>=0 && col<size);
    return matrix->set(row+j, col+i, channel, value);
}



template <class Func>
void parallel_for_rows(int height, int width, int channels, Func func, int min_rows_per_thread = 50) {
    int num_threads = std::max(1, std::min(
        static_cast<int>(std::thread::hardware_concurrency()),
        height / min_rows_per_thread
    ));
    
    if (num_threads <= 1 || height < min_rows_per_thread * 2) {
     
        for (int j = 0; j < height; j++) {
            func(j, 0, 1);
        }
        return;
    }
    
    int rows_per_thread = height / num_threads;
    std::vector<std::future<void>> futures;
    
    for (int t = 0; t < num_threads; t++) {
        int start_row = t * rows_per_thread;
        int end_row = (t == num_threads - 1) ? height : (t + 1) * rows_per_thread;
        
        futures.push_back(std::async(std::launch::async, [=, &func]() {
            for (int j = start_row; j < end_row; j++) {
                func(j, start_row, end_row - start_row);
            }
        }));
    }
    
  
    for (auto &future : futures) {
        future.get();
    }
}


template <class T, class Func>
auto parallel_reduce_rows(int height, int width, int channels, Func func, auto initial_value, int min_rows_per_thread = 50) {
    int num_threads = std::max(1, std::min(
        static_cast<int>(std::thread::hardware_concurrency()),
        height / min_rows_per_thread
    ));
    
    if (num_threads <= 1 || height < min_rows_per_thread * 2) {
        
        auto result = initial_value;
        for (int j = 0; j < height; j++) {
            result = func(j, result);
        }
        return result;
    }
    
    int rows_per_thread = height / num_threads;
    std::vector<std::future<decltype(initial_value)>> futures;
    
    for (int t = 0; t < num_threads; t++) {
        int start_row = t * rows_per_thread;
        int end_row = (t == num_threads - 1) ? height : (t + 1) * rows_per_thread;
        
        futures.push_back(std::async(std::launch::async, [=, &func]() {
            auto local_result = initial_value;
            for (int j = start_row; j < end_row; j++) {
                local_result = func(j, local_result);
            }
            return local_result;
        }));
    }
    
    
    auto final_result = initial_value;
    for (auto &future : futures) {
        auto thread_result = future.get();
        if constexpr (std::is_same_v<decltype(initial_value), float>) {
            if (thread_result > final_result) final_result = thread_result;
        } else {
            final_result = final_result + thread_result; // Para sumas
        }
    }
    
    return final_result;
}



template <class T> Image<T>::Image() {
    matrix = NULL;
}

template <class T> Image<T>::Image(int width, int height, int channels) {
    this->width = width;
    this->height = height;
    this->channels = channels;
    matrix = std::shared_ptr<T[]>(new T[height*width*channels]);
}

template <class T> Image<T>::Image(const Image<T> &a) {
    width = a.width;
    height = a.height;
    channels = a.channels;
    if (a.matrix != NULL) {
        matrix = a.matrix;
    }
    else{
        matrix = NULL;
    }
}

template <class T> Image<T>::~Image() {
    release();
}

template <class T> Image<T> Image<T>::operator=(const Image<T> &a) {
    if (this == &a) return *this;
    release();
    width = a.width;
    height = a.height;
    channels = a.channels;
    if (a.matrix != NULL) {
        matrix = a.matrix;
    }
    else{
        matrix = NULL;
    }
    return *this;
}

template <class T> void Image<T>::release() {
    matrix = NULL;  
}

template <class T> T Image<T>::get(int row, int col, int channel) const{
    return matrix[row*width*channels + col*channels + channel];
}

template <class T> void Image<T>::set(int row, int col, int channel, T value) {
    matrix[row*width*channels + col*channels + channel] = value;
}

template <class T> Image<T> Image<T>::operator*(const Image<T>& other) const {
    assert(width == other.width && height == other.height && channels == other.channels);
    Image<T> new_image(width, height, channels);
    
    parallel_for_rows(height, width, channels, [&](int j, int start, int count) {
        for (int i = 0; i < width; i++) {
            for (int c = 0; c < channels; c++) {
                new_image.set(j, i, c, this->get(j, i, c) * other.get(j, i, c));
            }
        }
    });
        
    return new_image;
}


template <class T> Image<T> Image<T>::operator*(float scalar) const {
    Image<T> new_image(width, height, channels);
    
    parallel_for_rows(height, width, channels, [&](int j, int start, int count) {
        for (int i = 0; i < width; i++) {
            for (int c = 0; c < channels; c++) {
                new_image.set(j, i, c, (T)(this->get(j, i, c) * scalar));
            }
        }
    });
        
    return new_image;
}


template <class T> Image<T> Image<T>::operator+(const Image<T>& other) const {
    assert(width == other.width && height == other.height && channels == other.channels);
    Image<T> new_image(width, height, channels);
    
    parallel_for_rows(height, width, channels, [&](int j, int start, int count) {
        for (int i = 0; i < width; i++) {
            for (int c = 0; c < channels; c++) {
                new_image.set(j, i, c, this->get(j, i, c) + other.get(j, i, c));
            }
        }
    });
        
    return new_image;
}


template <class T> Image<T> Image<T>::operator+(float scalar) const {
    Image<T> new_image(width, height, channels);
    
    parallel_for_rows(height, width, channels, [&](int j, int start, int count) {
        for (int i = 0; i < width; i++) {
            for (int c = 0; c < channels; c++) {
                new_image.set(j, i, c, ((T)this->get(j, i, c) + scalar));
            }
        }
    });
        
    return new_image;
}


template <class T> Image<T> Image<T>::operator-(const Image<T>& other) const {
    assert(width == other.width && height == other.height && channels == other.channels);
    Image<T> new_image(width, height, channels);
    
    parallel_for_rows(height, width, channels, [&](int j, int start, int count) {
        for (int i = 0; i < width; i++) {
            for (int c = 0; c < channels; c++) {
                new_image.set(j, i, c, this->get(j, i, c) - other.get(j, i, c));
            }
        }
    });
        
    return new_image;
}


template <class T> Image<T> Image<T>::operator-(float scalar) const {
    Image<T> new_image(width, height, channels);
    
    parallel_for_rows(height, width, channels, [&](int j, int start, int count) {
        for (int i = 0; i < width; i++) {
            for (int c = 0; c < channels; c++) {
                new_image.set(j, i, c, ((T)this->get(j, i, c) - scalar));
            }
        }
    });
        
    return new_image;
}


template <class T> Image<T> Image<T>::abs() const {
    Image<T> new_image(width, height, channels);
    
    parallel_for_rows(height, width, channels, [&](int j, int start, int count) {
        for (int i = 0; i < width; i++) {
            for (int c = 0; c < channels; c++) {
                new_image.set(j, i, c, (T)std::abs(this->get(j, i, c)));
            }
        }
    });
        
    return new_image;
}


template <class T> template <typename S> Image<S> Image<T>::convert() const {
    Image<S> new_image(width, height, channels);
    
    parallel_for_rows(height, width, channels, [&](int j, int start, int count) {
        for (int i = 0; i < width; i++) {
            for (int c = 0; c < channels; c++) {
                new_image.set(j, i, c, (S)this->get(j, i, c));
            }
        }
    });
        
    return new_image;
}


template <class T> Image<T> Image<T>::convolution(const Image<float> &kernel) const {
    assert(kernel.width % 2 != 0 && kernel.height % 2 != 0 && 
           kernel.width == kernel.height && kernel.channels == 1);
    
    int kernel_size = kernel.width;
    Image<T> convolved(width, height, channels);
    
    parallel_for_rows(height, width, channels, [&](int j, int start, int count) {
        for (int i = 0; i < width; i++) {
            for (int c = 0; c < channels; c++) {
                float sum = 0.0;
                for (int u = 0; u < kernel_size; u++) {
                    for (int v = 0; v < kernel_size; v++) {
                        int s = j + u - kernel_size / 2;
                        int t = i + v - kernel_size / 2;
                        
             
                        if (s < 0) s = 0;
                        else if (s >= height) s = height - 1;
                        if (t < 0) t = 0;
                        else if (t >= width) t = width - 1;
                        
                        sum += (this->get(s, t, c) * kernel.get(u, v, 0));
                    }
                }
                convolved.set(j, i, c, (T)(sum / (kernel_size * kernel_size)));
            }
        }
    }, 10); 
    return convolved;
}


template <class T> Image<T> Image<T>::to_grayscale() const {
    if (channels == 1) return convert<T>();
    
    Image<T> image(width, height, 1);
    
    parallel_for_rows(height, width, channels, [&](int j, int start, int count) {
        for (int i = 0; i < width; i++) {
            T gray_value = (T)(0.299 * this->get(j, i, 0) + 
                              0.587 * this->get(j, i, 1) + 
                              0.114 * this->get(j, i, 2));
            image.set(j, i, 0, gray_value);
        }
    });
    
    return image;
}


template <class T> Image<float> Image<T>::normalized() const {
    Image<float> new_image(width, height, channels);
    
 
    int num_threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    std::vector<std::future<std::pair<float, float>>> min_max_futures;
    
    int rows_per_thread = height / num_threads;
    
    for (int t = 0; t < num_threads; t++) {
        int start_row = t * rows_per_thread;
        int end_row = (t == num_threads - 1) ? height : (t + 1) * rows_per_thread;
        
        min_max_futures.push_back(std::async(std::launch::async, [=, this]() {
            float local_max = -999999999;
            float local_min = 999999999;
            
            for (int j = start_row; j < end_row; j++) {
                for (int i = 0; i < width; i++) {
                    for (int c = 0; c < channels; c++) {
                        T value = this->get(j, i, c);
                        if (value > local_max) local_max = value;
                        if (value < local_min) local_min = value;
                    }
                }
            }
            return std::make_pair(local_min, local_max);
        }));
    }
    
    
    float global_max = -999999999;
    float global_min = 999999999;
    
    for (auto &future : min_max_futures) {
        auto [local_min, local_max] = future.get();
        if (local_max > global_max) global_max = local_max;
        if (local_min < global_min) global_min = local_min;
    }
    
    
    float range = global_max - global_min;
    if (range == 0) range = 1; 
    
    parallel_for_rows(height, width, channels, [&](int j, int start, int count) {
        for (int i = 0; i < width; i++) {
            for (int c = 0; c < channels; c++) {
                float normalized_value = (this->get(j, i, c) - global_min) / range;
                new_image.set(j, i, c, normalized_value);
            }
        }
    });
        
    return new_image;
}


template <class T> std::vector<Block<T>> Image<T>::get_blocks(int block_size) {
    int depth = channels;
    assert(width % block_size == 0 && height % block_size == 0);
    std::vector<Block<T>> blocks;
    

    int total_blocks = (height / block_size) * (width / block_size);
    
    if (total_blocks > 100) { 
        int num_threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
        std::vector<std::future<std::vector<Block<T>>>> block_futures;
        
        int blocks_per_thread = total_blocks / num_threads;
        int blocks_created = 0;
        
        for (int t = 0; t < num_threads; t++) {
            int start_block = t * blocks_per_thread;
            int end_block = (t == num_threads - 1) ? total_blocks : (t + 1) * blocks_per_thread;
            
            block_futures.push_back(std::async(std::launch::async, [=, this]() {
                std::vector<Block<T>> local_blocks;
                int blocks_width = width / block_size;
                
                for (int idx = start_block; idx < end_block; idx++) {
                    int row = (idx / blocks_width) * block_size;
                    int col = (idx % blocks_width) * block_size;
                    
                    Block<T> b;
                    b.i = col;
                    b.j = row;
                    b.size = block_size;
                    b.rowsize = width * channels;
                    b.matrix = this;
                    b.depth = depth;
                    local_blocks.push_back(b);
                }
                return local_blocks;
            }));
        }
        
       
        for (auto &future : block_futures) {
            auto local_blocks = future.get();
            blocks.insert(blocks.end(), local_blocks.begin(), local_blocks.end());
        }
    } else {
        
        for (int row = 0; row < height; row += block_size) {
            for (int col = 0; col < width; col += block_size) {
                Block<T> b;
                b.i = col;
                b.j = row;
                b.size = block_size;
                b.rowsize = width * channels;
                b.matrix = this;
                b.depth = depth;
                blocks.push_back(b);
            }
        }
    }
    
    return blocks;
}

#endif
