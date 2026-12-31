// Signed INT8 actor with a byte RAM, one accumulator and a serial multiplier.
module shrike_actor #(
    parameter INPUTS_N = 44, WIDTH = 16,
    parameter SHIFT0 = 7, SHIFT1 = 9, SHIFT2 = 7
) (
    input wire clk, reset,
    input wire config_start, config_valid,
    input wire load_valid,
    input wire [7:0] data_in,
    output reg configured = 0,
    output wire load_ready,
    output reg result_valid,
    output reg [7:0] result_data,
    output reg [11:0] read_addr, write_addr,
    input wire [7:0] read_data,
    output reg [7:0] write_data,
    output wire memory_write
);
    localparam BIAS_START = WIDTH * (INPUTS_N + WIDTH + 5);
    localparam TABLE_START = BIAS_START + 4 * (2 * WIDTH + 5);
    localparam ACT_START = TABLE_START + 129;
    localparam MEMORY_SIZE = ACT_START + INPUTS_N + 2 * WIDTH;
    localparam ADDR_BITS = $clog2(MEMORY_SIZE);
    localparam LOAD=0, BIAS_REQ=1, BIAS_READ=2, ACT_REQ=3, WEIGHT_REQ=4,
               WEIGHT_READ=5, MAC=6, SCALE=7, TABLE_READ=8, WRITE=9;
    reg [3:0] state;
    reg [1:0] layer, bias_byte;
    reg [5:0] inputs_left, outputs_left;
    reg [ADDR_BITS-1:0] input_base, read_act, write_act, weight_addr, bias_addr;
    reg [ADDR_BITS-1:0] config_addr = 0;
    reg signed [31:0] accumulator;
    reg signed [15:0] multiplicand;
    reg [7:0] multiplier, lookup_addr;
    reg [2:0] bit_index;
    reg negative;
    reg [7:0] magnitude;
    wire [7:0] code = negative ? -magnitude : magnitude;
    assign load_ready = configured && state == LOAD;

    // Synchronous read and write ports allow mapping to block RAM.
    reg write_enable;
    assign memory_write = write_enable && !reset;
    always @* begin
        case (state)
            BIAS_REQ: read_addr = bias_addr;
            ACT_REQ: read_addr = read_act;
            WEIGHT_REQ: read_addr = weight_addr;
            default: read_addr = TABLE_START + lookup_addr;
        endcase
        write_enable = 0;
        write_addr = write_act;
        write_data = data_in;
        if (config_valid && !configured) begin
            write_addr = config_addr;
            write_enable = 1;
        end else if (state == LOAD && load_valid && configured) begin
            write_addr = read_act;
            write_enable = 1;
        end else if (state == WRITE && layer != 2) begin
            write_enable = 1;
            write_data = code;
        end
    end
    always @(posedge clk) begin
        if (config_start) begin
            configured <= 0;
            config_addr <= 0;
        end else if (config_valid && !configured && !reset) begin
            config_addr <= config_addr + 1'b1;
            if (config_addr == ACT_START - 1)
                configured <= 1;
        end
    end

    function [31:0] magnitude_scaled;
        input signed [31:0] value;
        input integer shift;
        reg [31:0] absolute_value;
        begin
            absolute_value = value[31] ? -value : value;
            magnitude_scaled = shift == 0 ? absolute_value
                : (absolute_value + (32'd1 << (shift - 1))) >> shift;
        end
    endfunction
    reg [31:0] scaled;
    always @* begin
        case (layer)
            0: scaled = magnitude_scaled(accumulator, SHIFT0);
            1: scaled = magnitude_scaled(accumulator, SHIFT1);
            default: scaled = magnitude_scaled(accumulator, SHIFT2);
        endcase
    end
    wire signed [31:0] extended_multiplicand = {{16{multiplicand[15]}}, multiplicand};

    always @(posedge clk or posedge reset) begin
        if (reset) begin
            state <= LOAD;
            read_act <= ACT_START;
            result_valid <= 0;
        end else begin
            result_valid <= 0;
            case (state)
                LOAD: if (load_valid && configured) begin
                    read_act <= read_act + 1'b1;
                    if (read_act == ACT_START + INPUTS_N - 1) begin
                        layer <= 0;
                        input_base <= ACT_START;
                        write_act <= ACT_START + INPUTS_N;
                        weight_addr <= 0;
                        bias_addr <= BIAS_START;
                        bias_byte <= 0;
                        outputs_left <= WIDTH;
                        state <= BIAS_REQ;
                    end
                end
                BIAS_REQ: state <= BIAS_READ;
                BIAS_READ: begin
                    accumulator <= {accumulator[23:0], read_data};
                    bias_addr <= bias_addr + 1'b1;
                    bias_byte <= bias_byte + 1'b1;
                    read_act <= input_base;
                    inputs_left <= layer == 0 ? INPUTS_N : WIDTH;
                    state <= bias_byte == 3 ? ACT_REQ : BIAS_REQ;
                end
                ACT_REQ: state <= WEIGHT_REQ;
                WEIGHT_REQ: begin
                    multiplicand <= {{8{read_data[7]}}, read_data};
                    state <= WEIGHT_READ;
                end
                WEIGHT_READ: begin
                    multiplier <= read_data;
                    bit_index <= 0;
                    read_act <= read_act + 1'b1;
                    weight_addr <= weight_addr + 1'b1;
                    state <= MAC;
                end
                MAC: begin
                    if (multiplier[0])
                        accumulator <= bit_index == 7
                            ? accumulator - extended_multiplicand : accumulator + extended_multiplicand;
                    multiplicand <= multiplicand <<< 1;
                    multiplier <= multiplier >> 1;
                    bit_index <= bit_index + 1'b1;
                    if (bit_index == 7) begin
                        inputs_left <= inputs_left - 1'b1;
                        state <= inputs_left == 1 ? SCALE : ACT_REQ;
                    end
                end
                SCALE: begin
                    negative <= accumulator[31];
                    lookup_addr <= scaled > 128 ? 8'd128 : scaled[7:0];
                    state <= TABLE_READ;
                end
                TABLE_READ: state <= WRITE;
                WRITE: begin
                    write_act <= write_act + 1'b1;
                    outputs_left <= outputs_left - 1'b1;
                    if (layer == 2) begin
                        result_valid <= 1;
                        result_data <= code;
                    end
                    if (outputs_left != 1) begin
                        state <= BIAS_REQ;
                    end else if (layer == 2) begin
                        state <= LOAD;
                        read_act <= ACT_START;
                    end else begin
                        layer <= layer + 1'b1;
                        input_base <= layer == 0 ? ACT_START + INPUTS_N : ACT_START + INPUTS_N + WIDTH;
                        outputs_left <= layer == 0 ? WIDTH : 5;
                        state <= BIAS_REQ;
                    end
                end
                default: state <= LOAD;
            endcase
        end
    end

    always @* begin
        if (layer == 2)
            magnitude = lookup_addr >= 127 ? 8'd127 : lookup_addr;
        else
            magnitude = read_data;
    end
endmodule
