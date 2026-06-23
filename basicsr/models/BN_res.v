module BN_res(
        input           clk             ,
        input           rst_n           ,
        input           core_start      ,
        input           add_flag        ,
        input  [1:0]    size            ,
        input  [1:0]    stride          ,
        //input           change_en       ,
        input           bn_en           ,
        input  [31:0]   float_a         ,
        input  [31:0]   float_x         ,
        input  [31:0]   float_b         ,
        output [31:0]   bn_result       ,     
        output          bn_done         ,
        output          bn_request
);

    reg     en_d    ;
    reg     en_dd   ;
    reg     en_ddd  ;
    reg     en_dddd ;
    reg     en_5d   ;
    reg     en_6d   ;
    //reg [1:0]   change_en_pose;
    reg         bn_req;
    reg [1:0]   bn_en_pose;
    reg [1:0]   add_flag_pose;
    reg [5:0]       req_cnt;
    reg             bn_req_d                     ;
    reg             bn_req_2d                    ;
    reg             bn_req_3d                    ;
    reg             bn_req_4d                    ;
    reg             bn_req_5d                    ;
    reg             bn_req_6d                    ;
    reg             bn_req_7d                    ;
    reg [4:0]   conv_valid_cnt  ;


    wire [31:0] a_buf_to_multi   ;
    wire [31:0] x_buf_to_multi   ;
    wire [31:0] b_buf_to_add     ;
	wire [31:0] a_multi_to_add   ;
	wire [31:0] add_float_result ;




    BN_data_buf_res u_BN_data_buffer_res(
        .clk          (clk              )   ,
        .rst_n        (rst_n            )   ,
        .add_flag     (add_flag         )   ,
        .bn_en        (bn_en            )   ,
        .core_start   (core_start       )   ,
        //.change_en    (change_en        )   ,
        .bn_request   (bn_request       )   ,
        .float_a      (float_a          )   ,
        .float_x      (float_x          )   ,
        .float_b      (float_b          )   ,
        .a_buffer     (a_buf_to_multi   )   ,
        .x_buffer     (x_buf_to_multi   )   ,
        .b_buffer     (b_buf_to_add     )  
	);
//port to be changed
	BN_multiply_res u_BN_multiply_res(
        .clk          (clk           )  ,
        .rst_n        (rst_n         )  ,
        .float_a      (a_buf_to_multi)  ,
        .float_x      (x_buf_to_multi)  ,
        .float_o      (a_multi_to_add)  
	);


	BN_add_res u_BN_add_res(
        .clk          (clk           )  ,
        .rst_n        (rst_n         )  ,
        .add_float_a  (a_multi_to_add      )  ,
        .add_float_b  (b_buf_to_add        )  ,
        .add_float_o  (bn_result    )
	);
/*
	BN_output_buffer u_BN_output_buffer(
        .clk             (clk              )  ,
        .rst_n           (rst_n            )  ,
        .add_result      (add_float_result )  ,
        .add_result_d    (bn_result        )
	);*/

		always @(posedge clk or negedge rst_n)
		begin
				if(!rst_n)
				begin
						en_d   <= 'b0 ;
						en_dd  <= 'b0 ;
						en_ddd <= 'b0 ;
                        en_dddd<= 'b0 ;
                        en_5d  <= 'b0   ;
                        en_6d  <= 'b0   ;
				end
				else 
				begin
						en_d   <= bn_en ;
						en_dd  <= en_d ;
						en_ddd <= en_dd ;
                        en_dddd<= en_ddd;
                        en_5d  <= en_dddd;
                        en_6d  <= en_5d;
				end
		end
		assign bn_done  = en_6d;
    //bn_request
    /*
    always @(posedge clk or negedge rst_n)
        begin
            if(!rst_n)                      change_en_pose  <=  'b0                             ;
            else                            change_en_pose  <=  {change_en_pose[0],change_en}   ;
        end
    */
    always @(posedge clk or negedge rst_n)
        begin
            if(!rst_n)                      bn_en_pose  <=  'b0                             ;
            else                            bn_en_pose  <=  {bn_en_pose[0],bn_en}   ;
        end

    always @(posedge clk or negedge rst_n)
        begin
            if(!rst_n)                      add_flag_pose  <=  'b0                                ;
            else                            add_flag_pose  <=  {add_flag_pose[0],add_flag}    ;
        end

    always@(posedge clk or negedge rst_n)
        begin
            if(!rst_n)                                              conv_valid_cnt  <= 'b0;
            else if(!core_start)                                    conv_valid_cnt  <= 'b0;
            else if(bn_en_pose == 2'b01)                            conv_valid_cnt  <= conv_valid_cnt + 1;
            else                                                    conv_valid_cnt  <= conv_valid_cnt;
        end
    always@(posedge clk or negedge rst_n)
        begin
            if(!rst_n)                      req_cnt <= 'b0;
            else if(!core_start)            req_cnt <= 'b0;
            else if(!bn_req)                req_cnt <= 'b0;
            else if(bn_req)                 req_cnt <= req_cnt + 'b1;
            else                            req_cnt <= req_cnt;
        end

    
    always@(posedge clk or negedge rst_n)
        begin
            if(!rst_n)                                                          bn_req  <= 'b0;
            else if(add_flag_pose == 2'b01)                                     bn_req  <= 'b1;
            else if(size == 'b10 && stride == 'b01 && conv_valid_cnt == 'd4)    bn_req  <= 'b0;
            else if(size == 'b11 && stride == 'b01 && conv_valid_cnt == 'd8)    bn_req  <= 'b0;
            else if(bn_en_pose == 2'b10  )                                      bn_req  <= 'b1;
            else if(req_cnt == 'd36        )                                    bn_req  <= 'b0;
            else                                                                bn_req  <= bn_req;
        end


        always@(posedge clk or negedge rst_n)
        begin
            if(!rst_n)
                begin
                            bn_req_d     <=  0;
                            bn_req_2d    <=  0;
                            bn_req_3d    <=  0;
                            bn_req_4d    <=  0;
                            bn_req_5d    <=  0;
                            bn_req_6d    <=  0;
                            bn_req_7d    <=  0;
                end
            else if(!core_start)
                begin
                            bn_req_d     <=  0;
                            bn_req_2d    <=  0;
                            bn_req_3d    <=  0;
                            bn_req_4d    <=  0; 
                            bn_req_5d    <=  0;
                            bn_req_6d    <=  0;
                            bn_req_7d    <=  0;
                end
            /*else if(change_en_pose == 2'b01)
                begin
                            bn_req_d     <=  0;
                            bn_req_2d    <=  0;
                            bn_req_3d    <=  0;
                            bn_req_4d    <=  0;
                end*/
            else
                begin
                            bn_req_d     <=  bn_req;
                            bn_req_2d    <=  bn_req_d;
                            bn_req_3d    <=  bn_req_2d;
                            bn_req_4d    <=  bn_req_3d; 
                            bn_req_5d    <=  bn_req_4d; 
                            bn_req_6d    <=  bn_req_5d; 
                            bn_req_7d    <=  bn_req_6d; 
                end
        end


    assign bn_request    =   bn_req_7d   ;//original para: bn_req_4d;
        


endmodule
