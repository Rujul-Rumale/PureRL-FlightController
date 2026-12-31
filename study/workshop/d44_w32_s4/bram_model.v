module shrike_bram_model(input wire sck, cs_n, mosi, output wire miso);

reg [7:0] memory0 [0:511];
reg [7:0] data_out0;
wire [7:0] data_in0;
wire [8:0] read_addr0, write_addr0;
wire ren0, wen0, rclken0, wclken0;
always @(posedge sck) begin
    if (!ren0 && !rclken0) data_out0 <= memory0[read_addr0];
    if (!wen0 && !wclken0) memory0[write_addr0] <= data_in0;
end

reg [7:0] memory1 [0:511];
reg [7:0] data_out1;
wire [7:0] data_in1;
wire [8:0] read_addr1, write_addr1;
wire ren1, wen1, rclken1, wclken1;
always @(posedge sck) begin
    if (!ren1 && !rclken1) data_out1 <= memory1[read_addr1];
    if (!wen1 && !wclken1) memory1[write_addr1] <= data_in1;
end

reg [7:0] memory2 [0:511];
reg [7:0] data_out2;
wire [7:0] data_in2;
wire [8:0] read_addr2, write_addr2;
wire ren2, wen2, rclken2, wclken2;
always @(posedge sck) begin
    if (!ren2 && !rclken2) data_out2 <= memory2[read_addr2];
    if (!wen2 && !wclken2) memory2[write_addr2] <= data_in2;
end

reg [7:0] memory3 [0:511];
reg [7:0] data_out3;
wire [7:0] data_in3;
wire [8:0] read_addr3, write_addr3;
wire ren3, wen3, rclken3, wclken3;
always @(posedge sck) begin
    if (!ren3 && !rclken3) data_out3 <= memory3[read_addr3];
    if (!wen3 && !wclken3) memory3[write_addr3] <= data_in3;
end

reg [7:0] memory4 [0:511];
reg [7:0] data_out4;
wire [7:0] data_in4;
wire [8:0] read_addr4, write_addr4;
wire ren4, wen4, rclken4, wclken4;
always @(posedge sck) begin
    if (!ren4 && !rclken4) data_out4 <= memory4[read_addr4];
    if (!wen4 && !wclken4) memory4[write_addr4] <= data_in4;
end

reg [7:0] memory5 [0:511];
reg [7:0] data_out5;
wire [7:0] data_in5;
wire [8:0] read_addr5, write_addr5;
wire ren5, wen5, rclken5, wclken5;
always @(posedge sck) begin
    if (!ren5 && !rclken5) data_out5 <= memory5[read_addr5];
    if (!wen5 && !wclken5) memory5[write_addr5] <= data_in5;
end

reg [7:0] memory6 [0:511];
reg [7:0] data_out6;
wire [7:0] data_in6;
wire [8:0] read_addr6, write_addr6;
wire ren6, wen6, rclken6, wclken6;
always @(posedge sck) begin
    if (!ren6 && !rclken6) data_out6 <= memory6[read_addr6];
    if (!wen6 && !wclken6) memory6[write_addr6] <= data_in6;
end
shrike_top mapped (.sck(sck), .cs_n(cs_n), .mosi(mosi), .miso(miso), .BRAM0_DATA_OUT(data_out0), .BRAM0_DATA_IN(data_in0), .BRAM0_READ_ADDR(read_addr0), .BRAM0_WRITE_ADDR(write_addr0), .BRAM0_REN(ren0), .BRAM0_WEN(wen0), .BRAM0_RCLKEN(rclken0), .BRAM0_WCLKEN(wclken0), .BRAM1_DATA_OUT(data_out1), .BRAM1_DATA_IN(data_in1), .BRAM1_READ_ADDR(read_addr1), .BRAM1_WRITE_ADDR(write_addr1), .BRAM1_REN(ren1), .BRAM1_WEN(wen1), .BRAM1_RCLKEN(rclken1), .BRAM1_WCLKEN(wclken1), .BRAM2_DATA_OUT(data_out2), .BRAM2_DATA_IN(data_in2), .BRAM2_READ_ADDR(read_addr2), .BRAM2_WRITE_ADDR(write_addr2), .BRAM2_REN(ren2), .BRAM2_WEN(wen2), .BRAM2_RCLKEN(rclken2), .BRAM2_WCLKEN(wclken2), .BRAM3_DATA_OUT(data_out3), .BRAM3_DATA_IN(data_in3), .BRAM3_READ_ADDR(read_addr3), .BRAM3_WRITE_ADDR(write_addr3), .BRAM3_REN(ren3), .BRAM3_WEN(wen3), .BRAM3_RCLKEN(rclken3), .BRAM3_WCLKEN(wclken3), .BRAM4_DATA_OUT(data_out4), .BRAM4_DATA_IN(data_in4), .BRAM4_READ_ADDR(read_addr4), .BRAM4_WRITE_ADDR(write_addr4), .BRAM4_REN(ren4), .BRAM4_WEN(wen4), .BRAM4_RCLKEN(rclken4), .BRAM4_WCLKEN(wclken4), .BRAM5_DATA_OUT(data_out5), .BRAM5_DATA_IN(data_in5), .BRAM5_READ_ADDR(read_addr5), .BRAM5_WRITE_ADDR(write_addr5), .BRAM5_REN(ren5), .BRAM5_WEN(wen5), .BRAM5_RCLKEN(rclken5), .BRAM5_WCLKEN(wclken5), .BRAM6_DATA_OUT(data_out6), .BRAM6_DATA_IN(data_in6), .BRAM6_READ_ADDR(read_addr6), .BRAM6_WRITE_ADDR(write_addr6), .BRAM6_REN(ren6), .BRAM6_WEN(wen6), .BRAM6_RCLKEN(rclken6), .BRAM6_WCLKEN(wclken6));
endmodule
