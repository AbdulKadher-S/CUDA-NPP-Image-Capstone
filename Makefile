NVCC = nvcc
TARGET = capstone

all: $(TARGET)

$(TARGET): src/main.cu
	$(NVCC) -O2 -o $(TARGET) src/main.cu

run: $(TARGET)
	./$(TARGET) data/input data/output

clean:
	rm -f $(TARGET)
