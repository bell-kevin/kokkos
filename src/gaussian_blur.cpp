#include <Kokkos_Core.hpp>
#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<int> default_sigma_values() {
  std::vector<int> values;
  values.reserve(10);
  for (int sigma = 1; sigma <= 10; ++sigma) {
    values.push_back(sigma);
  }
  return values;
}

struct ProgramOptions {
  std::string input_path;
  std::string output_prefix = "output";
  std::vector<int> sigmas;
  bool gather_output = false;
  bool verify = false;

  ProgramOptions() : sigmas(default_sigma_values()) {}
};

struct BmpMetadata {
  std::vector<char> header_bytes;
  std::int32_t width = 0;
  std::int32_t height = 0;
  std::uint16_t bits_per_pixel = 0;
  std::uint32_t pixel_data_offset = 0;
  std::uint32_t row_stride = 0;
};

using ImageView =
    Kokkos::View<unsigned char ***, Kokkos::LayoutRight, Kokkos::HostSpace>;
using KernelView =
    Kokkos::View<double **, Kokkos::LayoutRight, Kokkos::HostSpace>;

void print_usage(int rank) {
  if (rank == 0) {
    std::cout << "Usage: gaussian_blur.x --input <path> [options]\n"
              << "Options:\n"
              << "  --output-prefix <prefix>   Prefix for generated files\n"
              << "  --sigma <value>[,<value>...]  Comma-separated sigma values\n"
              << "  --sigma-range <min:max>   Inclusive sigma range\n"
              << "  --gather-output           Gather stripes and write a BMP on\n"
                 "                            rank 0\n"
              << "  --verify                  Print verification pixels (sigma=1)\n"
              << "  --help                    Show this message\n"
              << "\nDefaults: processes sigma values 1 through 10." << std::endl;
  }
}

ProgramOptions parse_program_options(int argc, char **argv, int rank) {
  ProgramOptions options;
  bool sigma_specified = false;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--input" && i + 1 < argc) {
      options.input_path = argv[++i];
    } else if (arg == "--output-prefix" && i + 1 < argc) {
      options.output_prefix = argv[++i];
    } else if (arg == "--sigma" && i + 1 < argc) {
      if (!sigma_specified) {
        options.sigmas.clear();
        sigma_specified = true;
      }
      std::string values = argv[++i];
      std::stringstream ss(values);
      std::string token;
      while (std::getline(ss, token, ',')) {
        if (token.empty()) {
          continue;
        }
        options.sigmas.push_back(std::stoi(token));
      }
    } else if (arg == "--sigma-range" && i + 1 < argc) {
      if (!sigma_specified) {
        options.sigmas.clear();
        sigma_specified = true;
      }
      std::string range = argv[++i];
      auto colon = range.find(':');
      if (colon == std::string::npos) {
        throw std::runtime_error("Expected min:max for --sigma-range");
      }
      int min_sigma = std::stoi(range.substr(0, colon));
      int max_sigma = std::stoi(range.substr(colon + 1));
      if (max_sigma < min_sigma) {
        throw std::runtime_error("Invalid --sigma-range interval");
      }
      for (int s = min_sigma; s <= max_sigma; ++s) {
        options.sigmas.push_back(s);
      }
    } else if (arg == "--gather-output") {
      options.gather_output = true;
    } else if (arg == "--verify") {
      options.verify = true;
    } else if (arg == "--help") {
      print_usage(rank);
      MPI_Abort(MPI_COMM_WORLD, 0);
    } else {
      std::stringstream msg;
      msg << "Unknown argument: " << arg;
      throw std::runtime_error(msg.str());
    }
  }

  if (options.input_path.empty()) {
    print_usage(rank);
    throw std::runtime_error("--input is required");
  }
  if (options.sigmas.empty()) {
    throw std::runtime_error("At least one sigma value must be provided");
  }
  for (int sigma : options.sigmas) {
    if (sigma <= 0) {
      throw std::runtime_error("Sigma values must be positive integers");
    }
  }
  std::sort(options.sigmas.begin(), options.sigmas.end());
  options.sigmas.erase(
      std::unique(options.sigmas.begin(), options.sigmas.end()),
      options.sigmas.end());
  return options;
}

BmpMetadata read_bmp_metadata(const std::string &path) {
  std::ifstream fin(path, std::ios::binary);
  if (!fin) {
    std::stringstream msg;
    msg << "Unable to open input file: " << path;
    throw std::runtime_error(msg.str());
  }

  BmpMetadata meta;
  char signature[2];
  fin.read(signature, 2);
  if (!fin || signature[0] != 'B' || signature[1] != 'M') {
    throw std::runtime_error("File is not a BMP image");
  }

  std::uint32_t file_size = 0;
  std::uint32_t reserved = 0;
  std::uint32_t offset = 0;
  fin.read(reinterpret_cast<char *>(&file_size), sizeof(file_size));
  fin.read(reinterpret_cast<char *>(&reserved), sizeof(reserved));
  fin.read(reinterpret_cast<char *>(&offset), sizeof(offset));

  std::int32_t header_size = 0;
  std::int32_t width = 0;
  std::int32_t height = 0;
  std::uint16_t planes = 0;
  std::uint16_t bits_per_pixel = 0;
  fin.read(reinterpret_cast<char *>(&header_size), sizeof(header_size));
  fin.read(reinterpret_cast<char *>(&width), sizeof(width));
  fin.read(reinterpret_cast<char *>(&height), sizeof(height));
  fin.read(reinterpret_cast<char *>(&planes), sizeof(planes));
  fin.read(reinterpret_cast<char *>(&bits_per_pixel), sizeof(bits_per_pixel));
  if (!fin) {
    throw std::runtime_error("Failed to read BMP header");
  }

  if (planes != 1) {
    throw std::runtime_error("Unsupported BMP: planes must equal 1");
  }
  if (bits_per_pixel != 24) {
    throw std::runtime_error(
        "Unsupported BMP: only 24-bit images are supported");
  }
  if (height < 0) {
    throw std::runtime_error("Top-down BMPs are not supported");
  }

  meta.width = width;
  meta.height = height;
  meta.bits_per_pixel = bits_per_pixel;
  meta.pixel_data_offset = offset;
  meta.row_stride =
      ((static_cast<std::uint32_t>(bits_per_pixel) * width + 31) / 32) * 4;

  meta.header_bytes.resize(offset);
  fin.seekg(0, std::ios::beg);
  fin.read(meta.header_bytes.data(), static_cast<std::streamsize>(offset));
  return meta;
}

ImageView load_local_strip(const std::string &path, const BmpMetadata &meta,
                           std::int32_t start_row, std::int32_t row_count) {
  ImageView view("local_strip", row_count, meta.width, 3);
  if (row_count == 0) {
    return view;
  }

  std::ifstream fin(path, std::ios::binary);
  if (!fin) {
    std::stringstream msg;
    msg << "Unable to open input file: " << path;
    throw std::runtime_error(msg.str());
  }

  std::vector<unsigned char> row_buffer(meta.row_stride);
  for (std::int32_t local_row = 0; local_row < row_count; ++local_row) {
    std::int32_t global_row = start_row + local_row;
    std::streamoff offset = static_cast<std::streamoff>(meta.pixel_data_offset) +
                            static_cast<std::streamoff>(global_row) *
                                static_cast<std::streamoff>(meta.row_stride);
    fin.seekg(offset, std::ios::beg);
    fin.read(reinterpret_cast<char *>(row_buffer.data()),
             static_cast<std::streamsize>(meta.row_stride));
    if (!fin) {
      throw std::runtime_error("Failed to read BMP row data");
    }
    for (std::int32_t col = 0; col < meta.width; ++col) {
      std::size_t base = static_cast<std::size_t>(col) * 3;
      unsigned char blue = row_buffer[base + 0];
      unsigned char green = row_buffer[base + 1];
      unsigned char red = row_buffer[base + 2];
      view(local_row, col, 0) = red;
      view(local_row, col, 1) = green;
      view(local_row, col, 2) = blue;
    }
  }
  return view;
}

KernelView create_gaussian_kernel(int sigma) {
  const int radius = 3 * sigma - 1;
  const int size = 2 * radius + 1;
  KernelView kernel("gaussian_kernel", size, size);
  const double sigma_sq = static_cast<double>(sigma) * sigma;
  const double denom = 2.0 * sigma_sq;
  double sum = 0.0;
  for (int dy = -radius; dy <= radius; ++dy) {
    for (int dx = -radius; dx <= radius; ++dx) {
      const double dist_sq = static_cast<double>(dx * dx + dy * dy);
      const double weight = std::exp(-dist_sq / denom);
      kernel(dy + radius, dx + radius) = weight;
      sum += weight;
    }
  }
  if (sum == 0.0) {
    throw std::runtime_error("Gaussian kernel normalization failed");
  }
  const double norm = 1.0 / sum;
  for (int row = 0; row < size; ++row) {
    for (int col = 0; col < size; ++col) {
      kernel(row, col) *= norm;
    }
  }
  return kernel;
}

void copy_rows_to_buffer(const ImageView &view, std::int32_t start_row,
                         std::int32_t num_rows, std::vector<unsigned char> &buf) {
  const std::int32_t width = view.extent_int(1);
  const std::size_t per_row = static_cast<std::size_t>(width) * 3u;
  buf.resize(static_cast<std::size_t>(num_rows) * per_row);
  std::size_t index = 0;
  for (std::int32_t row = 0; row < num_rows; ++row) {
    for (std::int32_t col = 0; col < width; ++col) {
      for (int channel = 0; channel < 3; ++channel) {
        buf[index++] = view(start_row + row, col, channel);
      }
    }
  }
}

void copy_buffer_to_rows(const std::vector<unsigned char> &buf, ImageView &view,
                         std::int32_t start_row) {
  const std::int32_t width = view.extent_int(1);
  const std::size_t per_row = static_cast<std::size_t>(width) * 3u;
  const std::int32_t num_rows =
      static_cast<std::int32_t>(buf.size() / per_row);
  std::size_t index = 0;
  for (std::int32_t row = 0; row < num_rows; ++row) {
    for (std::int32_t col = 0; col < width; ++col) {
      for (int channel = 0; channel < 3; ++channel) {
        view(start_row + row, col, channel) = buf[index++];
      }
    }
  }
}

void replicate_row(const ImageView &source, std::int32_t source_row,
                   ImageView &dest, std::int32_t dest_row) {
  const std::int32_t width = source.extent_int(1);
  for (std::int32_t col = 0; col < width; ++col) {
    for (int channel = 0; channel < 3; ++channel) {
      dest(dest_row, col, channel) = source(source_row, col, channel);
    }
  }
}

void apply_gaussian_blur(const ImageView &input, ImageView &output,
                         std::int32_t global_start_row,
                         const BmpMetadata &meta, int sigma, int rank, int size,
                         MPI_Comm comm) {
  const int radius = 3 * sigma - 1;
  const int width = meta.width;
  const int local_rows = input.extent_int(0);
  Kokkos::deep_copy(output, input);

  if (radius <= 0 || local_rows == 0) {
    return;
  }

  if (radius > local_rows) {
    throw std::runtime_error("Gaussian radius larger than local strip");
  }

  const int prev_rank = (rank > 0) ? rank - 1 : MPI_PROC_NULL;
  const int next_rank = (rank + 1 < size) ? rank + 1 : MPI_PROC_NULL;
  const std::size_t halo_elements = static_cast<std::size_t>(radius) *
                                    static_cast<std::size_t>(width) * 3u;

  std::vector<unsigned char> send_bottom;
  std::vector<unsigned char> send_top;
  std::vector<unsigned char> recv_bottom(halo_elements);
  std::vector<unsigned char> recv_top(halo_elements);

  if (prev_rank != MPI_PROC_NULL) {
    copy_rows_to_buffer(input, 0, radius, send_bottom);
  }
  if (next_rank != MPI_PROC_NULL) {
    copy_rows_to_buffer(input, local_rows - radius, radius, send_top);
  }

  MPI_Request requests[4];
  int req_count = 0;
  if (prev_rank != MPI_PROC_NULL) {
    MPI_Irecv(recv_bottom.data(), static_cast<int>(halo_elements), MPI_UNSIGNED_CHAR,
              prev_rank, 0, comm, &requests[req_count++]);
  }
  if (next_rank != MPI_PROC_NULL) {
    MPI_Irecv(recv_top.data(), static_cast<int>(halo_elements), MPI_UNSIGNED_CHAR,
              next_rank, 1, comm, &requests[req_count++]);
  }
  if (next_rank != MPI_PROC_NULL) {
    MPI_Isend(send_top.data(), static_cast<int>(halo_elements), MPI_UNSIGNED_CHAR,
              next_rank, 0, comm, &requests[req_count++]);
  }
  if (prev_rank != MPI_PROC_NULL) {
    MPI_Isend(send_bottom.data(), static_cast<int>(halo_elements), MPI_UNSIGNED_CHAR,
              prev_rank, 1, comm, &requests[req_count++]);
  }
  if (req_count > 0) {
    MPI_Waitall(req_count, requests, MPI_STATUSES_IGNORE);
  }

  ImageView padded("padded", local_rows + 2 * radius, width, 3);
  for (int row = 0; row < local_rows; ++row) {
    for (int col = 0; col < width; ++col) {
      for (int channel = 0; channel < 3; ++channel) {
        padded(radius + row, col, channel) = input(row, col, channel);
      }
    }
  }

  if (prev_rank != MPI_PROC_NULL) {
    copy_buffer_to_rows(recv_bottom, padded, 0);
  } else {
    for (int halo_row = 0; halo_row < radius; ++halo_row) {
      replicate_row(input, 0, padded, halo_row);
    }
  }
  if (next_rank != MPI_PROC_NULL) {
    copy_buffer_to_rows(recv_top, padded, radius + local_rows);
  } else {
    for (int halo_row = 0; halo_row < radius; ++halo_row) {
      replicate_row(input, local_rows - 1, padded,
                    radius + local_rows + halo_row);
    }
  }

  auto kernel = create_gaussian_kernel(sigma);
  const int kernel_size = kernel.extent_int(0);

  auto padded_view = padded;
  auto kernel_view = kernel;
  auto output_view = output;

  const int image_height = meta.height;

  Kokkos::MDRangePolicy<Kokkos::Rank<2>> policy({0, 0},
                                                {local_rows, width});

  Kokkos::parallel_for(
      "gaussian_blur", policy, KOKKOS_LAMBDA(const int local_row, const int col) {
        const int global_row = global_start_row + local_row;
        if (global_row < radius || global_row >= image_height - radius) {
          return;
        }
        if (col < radius || col >= width - radius) {
          return;
        }
        const int padded_row = local_row + radius;
        for (int channel = 0; channel < 3; ++channel) {
          double accum = 0.0;
          for (int ky = 0; ky < kernel_size; ++ky) {
            const int src_row = padded_row + ky - radius;
            for (int kx = 0; kx < kernel_size; ++kx) {
              const int src_col = col + kx - radius;
              const double weight = kernel_view(ky, kx);
              const double value =
                  static_cast<double>(padded_view(src_row, src_col, channel));
              accum += weight * value;
            }
          }
          if (accum < 0.0) {
            accum = 0.0;
          } else if (accum > 255.0) {
            accum = 255.0;
          }
          output_view(local_row, col, channel) =
              static_cast<unsigned char>(accum + 0.5);
        }
      });
  Kokkos::fence();
}

std::vector<int> compute_row_counts(int height, int size) {
  std::vector<int> counts(size, 0);
  const int base = height / size;
  const int remainder = height % size;
  for (int rank = 0; rank < size; ++rank) {
    counts[rank] = base + (rank < remainder ? 1 : 0);
  }
  return counts;
}

std::vector<int> compute_row_offsets(const std::vector<int> &counts) {
  std::vector<int> offsets(counts.size(), 0);
  int running = 0;
  for (std::size_t i = 0; i < counts.size(); ++i) {
    offsets[i] = running;
    running += counts[i];
  }
  return offsets;
}

void pack_local_output(const ImageView &view, std::vector<unsigned char> &buf) {
  const int rows = view.extent_int(0);
  const int width = view.extent_int(1);
  buf.resize(static_cast<std::size_t>(rows) * static_cast<std::size_t>(width) *
             3u);
  std::size_t index = 0;
  for (int row = 0; row < rows; ++row) {
    for (int col = 0; col < width; ++col) {
      unsigned char red = view(row, col, 0);
      unsigned char green = view(row, col, 1);
      unsigned char blue = view(row, col, 2);
      buf[index++] = blue;
      buf[index++] = green;
      buf[index++] = red;
    }
  }
}

void write_bmp(const std::string &path, const BmpMetadata &meta,
               const std::vector<unsigned char> &pixels) {
  std::ofstream fout(path, std::ios::binary);
  if (!fout) {
    std::stringstream msg;
    msg << "Unable to open output file: " << path;
    throw std::runtime_error(msg.str());
  }

  std::vector<char> header = meta.header_bytes;
  const std::uint32_t row_bytes = meta.width * 3u;
  const std::uint32_t padding = meta.row_stride - row_bytes;
  const std::uint32_t pixel_bytes = meta.row_stride * meta.height;
  const std::uint32_t new_file_size = meta.pixel_data_offset + pixel_bytes;
  std::memcpy(&header[2], &new_file_size, sizeof(new_file_size));
  fout.write(header.data(), static_cast<std::streamsize>(header.size()));

  std::vector<unsigned char> padding_bytes(padding, 0);
  for (int row = 0; row < meta.height; ++row) {
    const std::size_t offset =
        static_cast<std::size_t>(row) * static_cast<std::size_t>(row_bytes);
    fout.write(reinterpret_cast<const char *>(pixels.data() + offset),
               row_bytes);
    if (padding != 0) {
      fout.write(reinterpret_cast<const char *>(padding_bytes.data()),
                 padding);
    }
  }
}

void perform_verification(const ImageView &view, std::int32_t global_start_row,
                          MPI_Comm comm, int rank, int sigma) {
  if (sigma != 1) {
    return;
  }
  struct PixelQuery {
    int x;
    int y;
    std::array<int, 3> expected;
  };
  const std::array<PixelQuery, 5> queries{
      PixelQuery{8353, 9111, {252, 249, 248}},
      PixelQuery{8351, 9113, {141, 76, 68}},
      PixelQuery{6352, 15231, {67, 35, 18}},
      PixelQuery{10559, 10611, {191, 187, 172}},
      PixelQuery{10818, 20226, {73, 75, 69}},
  };

  const int local_rows = view.extent_int(0);
  std::array<int, 5> found_flags{};
  std::array<std::array<int, 3>, 5> found_values{};
  for (std::size_t i = 0; i < queries.size(); ++i) {
    const auto &query = queries[i];
    const int local_row = query.y - global_start_row;
    if (local_row >= 0 && local_row < local_rows &&
        query.x >= 0 && query.x < view.extent_int(1)) {
      found_flags[i] = 1;
      for (int channel = 0; channel < 3; ++channel) {
        found_values[i][channel] = view(local_row, query.x, channel);
      }
    } else {
      found_flags[i] = 0;
      found_values[i] = {0, 0, 0};
    }
  }

  std::array<int, 5> global_flags{};
  std::array<std::array<int, 3>, 5> global_values{};
  const int flag_count = static_cast<int>(found_flags.size());
  const int value_count = static_cast<int>(found_values.size() * 3);
  MPI_Reduce(found_flags.data(), global_flags.data(), flag_count, MPI_INT,
             MPI_SUM, 0, comm);
  MPI_Reduce(found_values.data()->data(), global_values.data()->data(),
             value_count, MPI_INT, MPI_SUM, 0, comm);

  if (rank == 0) {
    std::cout << "Verification results (sigma=1):\n";
    for (std::size_t i = 0; i < queries.size(); ++i) {
      if (global_flags[i] > 0) {
        std::cout << "  Pixel (" << queries[i].x << ", " << queries[i].y
                  << ") -> (" << global_values[i][0] << ", "
                  << global_values[i][1] << ", " << global_values[i][2]
                  << ") expected (" << queries[i].expected[0] << ", "
                  << queries[i].expected[1] << ", "
                  << queries[i].expected[2] << ")\n";
      } else {
        std::cout << "  Pixel (" << queries[i].x << ", " << queries[i].y
                  << ") not owned by any rank\n";
      }
    }
  }
}

}  // namespace

int main(int argc, char **argv) {
  int provided = 0;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
  if (provided < MPI_THREAD_FUNNELED) {
    std::cerr << "MPI implementation does not provide required threading level"
              << std::endl;
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  Kokkos::initialize(argc, argv);
  {
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    ProgramOptions options;
    try {
      options = parse_program_options(argc, argv, rank);
    } catch (const std::exception &ex) {
      if (rank == 0) {
        std::cerr << "Error: " << ex.what() << std::endl;
      }
      MPI_Abort(MPI_COMM_WORLD, 1);
    }

    BmpMetadata metadata;
    try {
      metadata = read_bmp_metadata(options.input_path);
    } catch (const std::exception &ex) {
      if (rank == 0) {
        std::cerr << "Error reading BMP metadata: " << ex.what()
                  << std::endl;
      }
      MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int max_radius = 0;
    for (int sigma : options.sigmas) {
      max_radius = std::max(max_radius, 3 * sigma - 1);
    }

    if (max_radius > metadata.height) {
      if (rank == 0) {
        std::cerr
            << "Largest requested sigma requires radius " << max_radius
            << ", which exceeds the image height of " << metadata.height
            << " rows. Reduce the sigma range or choose a taller image."
            << std::endl;
      }
      MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int active_size = size;
    if (max_radius > 0) {
      int max_ranks = metadata.height / max_radius;
      if (max_ranks == 0) {
        max_ranks = 1;
      }
      active_size = std::min(size, max_ranks);
    }

    if (rank == 0 && active_size < size) {
      std::cout << "Image height " << metadata.height
                << " cannot support " << size
                << " stripes for sigma values up to " << options.sigmas.back()
                << ". Using " << active_size
                << " active rank(s) instead." << std::endl;
    }

    std::vector<int> counts(size, 0);
    if (active_size > 0) {
      auto active_counts = compute_row_counts(metadata.height, active_size);
      for (int r = 0; r < active_size; ++r) {
        counts[r] = active_counts[r];
      }
    }

    auto offsets = compute_row_offsets(counts);
    const int local_rows = counts[rank];
    const int local_start_row = offsets[rank];
    const bool is_active = rank < active_size && local_rows > 0;

    ImageView original_strip;
    try {
      original_strip = load_local_strip(options.input_path, metadata,
                                        local_start_row, local_rows);
    } catch (const std::exception &ex) {
      if (rank == 0) {
        std::cerr << "Error reading BMP data: " << ex.what() << std::endl;
      }
      MPI_Abort(MPI_COMM_WORLD, 1);
    }

    if (rank == 0) {
      std::cout << "Loaded image " << metadata.width << "x" << metadata.height
                << " (rows per rank may vary)." << std::endl;
    }

    ImageView working("working", local_rows, metadata.width, 3);
    ImageView output("output", local_rows, metadata.width, 3);

    int min_rows = 0;
    if (active_size > 0) {
      min_rows =
          *std::min_element(counts.begin(), counts.begin() + active_size);
    }

    for (int sigma : options.sigmas) {
      const int radius = 3 * sigma - 1;
      if (radius > min_rows) {
        if (rank == 0) {
          std::cout << "Sigma " << sigma
                    << " skipped: required radius " << radius
                    << " exceeds the smallest local strip (" << min_rows
                    << " rows)." << std::endl;
        }
        continue;
      }
      if (is_active) {
        Kokkos::deep_copy(working, original_strip);
      }
      MPI_Barrier(MPI_COMM_WORLD);
      double start = MPI_Wtime();
      try {
        if (is_active) {
          apply_gaussian_blur(working, output, local_start_row, metadata, sigma,
                              rank, active_size, MPI_COMM_WORLD);
        }
      } catch (const std::exception &ex) {
        if (rank == 0) {
          std::cerr << "Error during Gaussian blur: " << ex.what()
                    << std::endl;
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
      }
      MPI_Barrier(MPI_COMM_WORLD);
      double elapsed = MPI_Wtime() - start;
      double max_elapsed = 0.0;
      MPI_Reduce(&elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0,
                 MPI_COMM_WORLD);
      if (rank == 0) {
        std::cout << "Sigma " << sigma << ": processing time "
                  << max_elapsed * 1000.0 << " ms" << std::endl;
      }

      if (options.verify) {
        perform_verification(output, local_start_row, MPI_COMM_WORLD, rank,
                             sigma);
      }

      if (options.gather_output) {
        std::vector<unsigned char> local_pixels;
        pack_local_output(output, local_pixels);

        std::vector<int> counts_bytes(size);
        std::vector<int> displs_bytes(size);
        for (int r = 0; r < size; ++r) {
          counts_bytes[r] = counts[r] * metadata.width * 3;
        }
        displs_bytes[0] = 0;
        for (int r = 1; r < size; ++r) {
          displs_bytes[r] = displs_bytes[r - 1] + counts_bytes[r - 1];
        }

        std::vector<unsigned char> gathered;
        if (rank == 0) {
          gathered.resize(static_cast<std::size_t>(metadata.height) *
                          static_cast<std::size_t>(metadata.width) * 3u);
        }

        unsigned char *recv_ptr =
            rank == 0 ? gathered.data() : static_cast<unsigned char *>(nullptr);
        MPI_Gatherv(local_pixels.data(), counts_bytes[rank], MPI_UNSIGNED_CHAR,
                    recv_ptr, counts_bytes.data(), displs_bytes.data(),
                    MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);

        if (rank == 0) {
          std::ostringstream filename;
          filename << options.output_prefix << "_sigma" << sigma << ".bmp";
          try {
            write_bmp(filename.str(), metadata, gathered);
          } catch (const std::exception &ex) {
            std::cerr << "Failed to write output image: " << ex.what()
                      << std::endl;
          }
        }
      }

    }
  }
  Kokkos::finalize();
  MPI_Finalize();
  return 0;
}
