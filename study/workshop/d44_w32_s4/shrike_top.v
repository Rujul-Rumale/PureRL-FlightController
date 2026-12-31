(* top *) module shrike_top (
    (* iopad_external_pin, clkbuf_inhibit *) input wire  sck,
    (* iopad_external_pin *) input wire  cs_n,
    (* iopad_external_pin *) input wire  mosi,
    (* iopad_external_pin *) output wire  miso,
    (* iopad_external_pin *) output wire  miso_oe,
    (* iopad_external_pin *) output wire  ext_en0,
    (* iopad_external_pin *) output wire  sck_out,
    (* iopad_external_pin *) input wire [7:0] BRAM0_DATA_OUT,
    (* iopad_external_pin *) output wire [7:0] BRAM0_DATA_IN,
    (* iopad_external_pin *) output wire [8:0] BRAM0_READ_ADDR,
    (* iopad_external_pin *) output wire [8:0] BRAM0_WRITE_ADDR,
    (* iopad_external_pin *) output wire [1:0] BRAM0_RATIO,
    (* iopad_external_pin *) output wire  BRAM0_REN,
    (* iopad_external_pin *) output wire  BRAM0_WEN,
    (* iopad_external_pin *) output wire  BRAM0_RCLKEN,
    (* iopad_external_pin *) output wire  BRAM0_WCLKEN,
    (* iopad_external_pin *) input wire [7:0] BRAM1_DATA_OUT,
    (* iopad_external_pin *) output wire [7:0] BRAM1_DATA_IN,
    (* iopad_external_pin *) output wire [8:0] BRAM1_READ_ADDR,
    (* iopad_external_pin *) output wire [8:0] BRAM1_WRITE_ADDR,
    (* iopad_external_pin *) output wire [1:0] BRAM1_RATIO,
    (* iopad_external_pin *) output wire  BRAM1_REN,
    (* iopad_external_pin *) output wire  BRAM1_WEN,
    (* iopad_external_pin *) output wire  BRAM1_RCLKEN,
    (* iopad_external_pin *) output wire  BRAM1_WCLKEN,
    (* iopad_external_pin *) input wire [7:0] BRAM2_DATA_OUT,
    (* iopad_external_pin *) output wire [7:0] BRAM2_DATA_IN,
    (* iopad_external_pin *) output wire [8:0] BRAM2_READ_ADDR,
    (* iopad_external_pin *) output wire [8:0] BRAM2_WRITE_ADDR,
    (* iopad_external_pin *) output wire [1:0] BRAM2_RATIO,
    (* iopad_external_pin *) output wire  BRAM2_REN,
    (* iopad_external_pin *) output wire  BRAM2_WEN,
    (* iopad_external_pin *) output wire  BRAM2_RCLKEN,
    (* iopad_external_pin *) output wire  BRAM2_WCLKEN,
    (* iopad_external_pin *) input wire [7:0] BRAM3_DATA_OUT,
    (* iopad_external_pin *) output wire [7:0] BRAM3_DATA_IN,
    (* iopad_external_pin *) output wire [8:0] BRAM3_READ_ADDR,
    (* iopad_external_pin *) output wire [8:0] BRAM3_WRITE_ADDR,
    (* iopad_external_pin *) output wire [1:0] BRAM3_RATIO,
    (* iopad_external_pin *) output wire  BRAM3_REN,
    (* iopad_external_pin *) output wire  BRAM3_WEN,
    (* iopad_external_pin *) output wire  BRAM3_RCLKEN,
    (* iopad_external_pin *) output wire  BRAM3_WCLKEN,
    (* iopad_external_pin *) input wire [7:0] BRAM4_DATA_OUT,
    (* iopad_external_pin *) output wire [7:0] BRAM4_DATA_IN,
    (* iopad_external_pin *) output wire [8:0] BRAM4_READ_ADDR,
    (* iopad_external_pin *) output wire [8:0] BRAM4_WRITE_ADDR,
    (* iopad_external_pin *) output wire [1:0] BRAM4_RATIO,
    (* iopad_external_pin *) output wire  BRAM4_REN,
    (* iopad_external_pin *) output wire  BRAM4_WEN,
    (* iopad_external_pin *) output wire  BRAM4_RCLKEN,
    (* iopad_external_pin *) output wire  BRAM4_WCLKEN,
    (* iopad_external_pin *) input wire [7:0] BRAM5_DATA_OUT,
    (* iopad_external_pin *) output wire [7:0] BRAM5_DATA_IN,
    (* iopad_external_pin *) output wire [8:0] BRAM5_READ_ADDR,
    (* iopad_external_pin *) output wire [8:0] BRAM5_WRITE_ADDR,
    (* iopad_external_pin *) output wire [1:0] BRAM5_RATIO,
    (* iopad_external_pin *) output wire  BRAM5_REN,
    (* iopad_external_pin *) output wire  BRAM5_WEN,
    (* iopad_external_pin *) output wire  BRAM5_RCLKEN,
    (* iopad_external_pin *) output wire  BRAM5_WCLKEN,
    (* iopad_external_pin *) input wire [7:0] BRAM6_DATA_OUT,
    (* iopad_external_pin *) output wire [7:0] BRAM6_DATA_IN,
    (* iopad_external_pin *) output wire [8:0] BRAM6_READ_ADDR,
    (* iopad_external_pin *) output wire [8:0] BRAM6_WRITE_ADDR,
    (* iopad_external_pin *) output wire [1:0] BRAM6_RATIO,
    (* iopad_external_pin *) output wire  BRAM6_REN,
    (* iopad_external_pin *) output wire  BRAM6_WEN,
    (* iopad_external_pin *) output wire  BRAM6_RCLKEN,
    (* iopad_external_pin *) output wire  BRAM6_WCLKEN
);
wire [11:0] read_addr, write_addr;
wire [7:0] write_data;
reg [7:0] read_data;
wire memory_write;
reg [2:0] read_bank;
assign ext_en0 = 1'b1;
assign sck_out = sck;
always @(posedge sck) read_bank <= read_addr[11:9];
always @* begin
  case (read_bank)
    0: read_data = BRAM0_DATA_OUT; 1: read_data = BRAM1_DATA_OUT; 2: read_data = BRAM2_DATA_OUT; 3: read_data = BRAM3_DATA_OUT; 4: read_data = BRAM4_DATA_OUT; 5: read_data = BRAM5_DATA_OUT; 6: read_data = BRAM6_DATA_OUT;
    default: read_data = 8'b0;
  endcase
end
assign BRAM0_DATA_IN = write_data;
assign BRAM0_READ_ADDR = read_addr[8:0];
assign BRAM0_WRITE_ADDR = write_addr[8:0];
assign BRAM0_RATIO = 2'b00;
assign BRAM0_REN = read_addr[11:9] != 0;
assign BRAM0_RCLKEN = BRAM0_REN;
assign BRAM0_WEN = !memory_write || write_addr[11:9] != 0;
assign BRAM0_WCLKEN = BRAM0_WEN;
assign BRAM1_DATA_IN = write_data;
assign BRAM1_READ_ADDR = read_addr[8:0];
assign BRAM1_WRITE_ADDR = write_addr[8:0];
assign BRAM1_RATIO = 2'b00;
assign BRAM1_REN = read_addr[11:9] != 1;
assign BRAM1_RCLKEN = BRAM1_REN;
assign BRAM1_WEN = !memory_write || write_addr[11:9] != 1;
assign BRAM1_WCLKEN = BRAM1_WEN;
assign BRAM2_DATA_IN = write_data;
assign BRAM2_READ_ADDR = read_addr[8:0];
assign BRAM2_WRITE_ADDR = write_addr[8:0];
assign BRAM2_RATIO = 2'b00;
assign BRAM2_REN = read_addr[11:9] != 2;
assign BRAM2_RCLKEN = BRAM2_REN;
assign BRAM2_WEN = !memory_write || write_addr[11:9] != 2;
assign BRAM2_WCLKEN = BRAM2_WEN;
assign BRAM3_DATA_IN = write_data;
assign BRAM3_READ_ADDR = read_addr[8:0];
assign BRAM3_WRITE_ADDR = write_addr[8:0];
assign BRAM3_RATIO = 2'b00;
assign BRAM3_REN = read_addr[11:9] != 3;
assign BRAM3_RCLKEN = BRAM3_REN;
assign BRAM3_WEN = !memory_write || write_addr[11:9] != 3;
assign BRAM3_WCLKEN = BRAM3_WEN;
assign BRAM4_DATA_IN = write_data;
assign BRAM4_READ_ADDR = read_addr[8:0];
assign BRAM4_WRITE_ADDR = write_addr[8:0];
assign BRAM4_RATIO = 2'b00;
assign BRAM4_REN = read_addr[11:9] != 4;
assign BRAM4_RCLKEN = BRAM4_REN;
assign BRAM4_WEN = !memory_write || write_addr[11:9] != 4;
assign BRAM4_WCLKEN = BRAM4_WEN;
assign BRAM5_DATA_IN = write_data;
assign BRAM5_READ_ADDR = read_addr[8:0];
assign BRAM5_WRITE_ADDR = write_addr[8:0];
assign BRAM5_RATIO = 2'b00;
assign BRAM5_REN = read_addr[11:9] != 5;
assign BRAM5_RCLKEN = BRAM5_REN;
assign BRAM5_WEN = !memory_write || write_addr[11:9] != 5;
assign BRAM5_WCLKEN = BRAM5_WEN;
assign BRAM6_DATA_IN = write_data;
assign BRAM6_READ_ADDR = read_addr[8:0];
assign BRAM6_WRITE_ADDR = write_addr[8:0];
assign BRAM6_RATIO = 2'b00;
assign BRAM6_REN = read_addr[11:9] != 6;
assign BRAM6_RCLKEN = BRAM6_REN;
assign BRAM6_WEN = !memory_write || write_addr[11:9] != 6;
assign BRAM6_WCLKEN = BRAM6_WEN;
spi_actor #(.INPUTS_N(44), .WIDTH(32), .SHIFT0(7), .SHIFT1(10), .SHIFT2(9)) policy (
 .sck(sck), .cs_n(cs_n), .mosi(mosi), .miso(miso), .miso_en(miso_oe),
 .read_addr(read_addr), .write_addr(write_addr), .read_data(read_data),
 .write_data(write_data), .memory_write(memory_write)
);
endmodule
