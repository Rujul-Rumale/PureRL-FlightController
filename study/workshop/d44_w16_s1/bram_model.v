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
shrike_top mapped (.sck(sck), .cs_n(cs_n), .mosi(mosi), .miso(miso), .BRAM0_DATA_OUT(data_out0), .BRAM0_DATA_IN(data_in0), .BRAM0_READ_ADDR(read_addr0), .BRAM0_WRITE_ADDR(write_addr0), .BRAM0_REN(ren0), .BRAM0_WEN(wen0), .BRAM0_RCLKEN(rclken0), .BRAM0_WCLKEN(wclken0), .BRAM1_DATA_OUT(data_out1), .BRAM1_DATA_IN(data_in1), .BRAM1_READ_ADDR(read_addr1), .BRAM1_WRITE_ADDR(write_addr1), .BRAM1_REN(ren1), .BRAM1_WEN(wen1), .BRAM1_RCLKEN(rclken1), .BRAM1_WCLKEN(wclken1), .BRAM2_DATA_OUT(data_out2), .BRAM2_DATA_IN(data_in2), .BRAM2_READ_ADDR(read_addr2), .BRAM2_WRITE_ADDR(write_addr2), .BRAM2_REN(ren2), .BRAM2_WEN(wen2), .BRAM2_RCLKEN(rclken2), .BRAM2_WCLKEN(wclken2));
endmodule
